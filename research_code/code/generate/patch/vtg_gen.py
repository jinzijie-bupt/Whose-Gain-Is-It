#!/usr/bin/env python3
"""vtg_gen.py - generation-only VTG evaluator for the VTG protocol study.

Every presentation / protocol factor is a flag, so one cell of the design = one invocation:
  --backend hf|vllm        inference engine (hf runs under whatever transformers the venv has)
  --prompt NAME            template from prompts.json
  --order video_first|text_first
  --fps / --total-pixels / --max-frames / --min-pixels   visual budget
  --video-meta pass|omit   pass = hand the processor explicit video metadata (fps, frame count), as the
                           an earlier tf5 evaluator does; omit = the older README call (fps only as a kwarg),
                           which newer transformers may silently ignore.
  --temperature / --top-p / --seed   decoding (v2.2); default greedy, identical to v2/v2.1
Rows keep the FULL raw output; parsing and scoring live in vtg_score.py, so parser choice costs no GPU.
Writes <out>.partial.jsonl while running (resumable), then <out> (json list) and <out>.meta.json.
"""
import argparse, hashlib, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
# qwen_vl_utils picks the first importable reader (torchcodec > decord > torchvision), so the decoder silently differs
# between venvs; pin it for every backend unless a run sets it on purpose.
os.environ.setdefault('FORCE_QWENVL_VIDEO_READER', 'decord')
ROOT = os.environ.get('VTG_DATA_ROOT', 'data')
DATASETS = {
    # name: (loader kind, annotation path, video dir)
    'charades_sta': ('sta_txt', f'{ROOT}/charades_sta/anno/charades_sta_test.txt', f'{ROOT}/charades_sta/Charades_v1_480'),
    'charades_tl': ('timelens', f'{ROOT}/TimeLens-Bench/charades-timelens.json', f'{ROOT}/charades_sta/Charades_v1_480'),
    'qvh_tl': ('timelens', f'{ROOT}/TimeLens-Bench/qvhighlights-timelens.json', os.environ.get('VTG_QVH_VIDEOS', f'{ROOT}/qvhighlights/videos')),
    # synthetic timing check (make_canary.py): known red-screen span inside looped Charades footage
    'canary': ('timelens', os.environ.get('VTG_CANARY_ROOT', f'{ROOT}/canary') + '/canary.json', os.environ.get('VTG_CANARY_ROOT', f'{ROOT}/canary') + '/videos'),
}


def sha16_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]


def load_items(name):
    kind, ann, vdir = DATASETS[name]
    items = []
    if kind == 'sta_txt':  # line order = qid, identical to an earlier loader
        with open(ann) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                head, cap = line.split('##', 1)
                p = head.split()
                items.append({'qid': i, 'video': p[0] + '.mp4', 'query': cap, 'gs': float(p[1]), 'ge': float(p[2])})
    elif kind == 'timelens':  # qid = running index over (video in file order, query in list order)
        d = json.load(open(ann))
        k = 0
        for vid, rec in d.items():
            for q, sp in zip(rec['queries'], rec['spans']):
                items.append({'qid': k, 'video': vid + '.mp4', 'query': q, 'gs': float(sp[0]), 'ge': float(sp[1]),
                              'dur': float(rec['duration'])})
                k += 1
    for it in items:
        it['path'] = os.path.join(vdir, it['video'])
    return items


def family_of(model_path):
    cfg = json.load(open(os.path.join(model_path, 'config.json')))
    mt = cfg.get('model_type', '')
    if mt == 'qwen2_5_vl':
        return 'qwen25'
    if mt in ('qwen3_vl', 'qwen3_vl_moe'):
        return 'qwen3'
    if mt == 'llava_onevision':  # LLaVA-OneVision and the HF conversion of LLaVA-Video
        return 'llava'
    raise SystemExit(f'[gen] model_type {mt!r} not supported yet (absent, not zero)')


# LLaVA-Video's official time instruction (LLaVA-NeXT docs/LLaVA_Video_1003.md; the missing space after '.' is original)
LLAVA_TIME = ('The video lasts for {dur:.2f} seconds, and {n} frames are uniformly sampled from it. '
              'These frames are located at {times}.Please answer the following questions related to this video.')


def build_ap():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', choices=sorted(DATASETS), default='charades_sta')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--backend', choices=['hf', 'vllm'], default='hf')
    ap.add_argument('--prompt', default='timer1_default')
    ap.add_argument('--order', choices=['video_first', 'text_first'], default='video_first')
    ap.add_argument('--fps', type=float, default=2.0)
    ap.add_argument('--total-pixels', type=int, default=3584 * 28 * 28)
    ap.add_argument('--min-pixels', type=int, default=16 * 28 * 28)
    ap.add_argument('--max-frames', type=int, default=768)
    ap.add_argument('--total-tokens', type=int, default=None,
                    help='visual budget in tokens; overrides --total-pixels as tokens*u*u (u=28 Qwen2.5-VL, 32 Qwen3-VL), as TimeLens does')
    ap.add_argument('--min-tokens', type=int, default=None, help='per-frame floor in tokens; overrides --min-pixels the same way')
    ap.add_argument('--video-meta', choices=['pass', 'omit'], default='pass')
    ap.add_argument('--max-new-tokens', type=int, default=None)
    ap.add_argument('--frames', type=int, default=32, help='llava: frames sampled uniformly over the whole video')
    ap.add_argument('--time-instruction', choices=['on', 'off'], default='off',
                    help='llava: prepend LLaVA-Video\'s official "The video lasts for ... frames are located at ..." line')
    ap.add_argument('--prefetch', type=int, default=6, help='CPU threads decoding upcoming videos while the GPU generates')
    ap.add_argument('--batch', type=int, default=16, help='vllm: requests per generate() call')
    ap.add_argument('--gpu-mem', type=float, default=0.36, help='vllm: gpu_memory_utilization (fraction of the whole card)')
    ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--temperature', type=float, default=0.0, help='0 = greedy (default, every v2/v2.1 cell); >0 samples')
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    # --- code_dev/mech additions (review-fix 2026-09-30); defaults leave v2.2 behaviour unchanged ---
    ap.add_argument('--rope-fix', choices=['off', 'float'], default='off',
                    help='hf+Qwen2.5-VL: monkey-patch get_rope_index so tokens_per_second*spg is multiplied in float '
                         '(the upstream fix on transformers main); nothing else changes')
    ap.add_argument('--log-rope', type=int, default=0,
                    help='hf: for the first N items record the temporal M-RoPE ids that reach the rotary embedding '
                         'inside generate() (and Qwen3-VL timestamp text) to <out>.rope.jsonl')
    # --- code_dev_confounds addition (review-fix round 2, 2026-10-01); default None leaves behaviour unchanged ---
    ap.add_argument('--repetition-penalty', type=float, default=None,
                    help='hf: override the repetition_penalty inherited from the checkpoint generation_config.json '
                         '(None = inherit, as every earlier cell did)')
    return ap


def apply_rope_fix(transformers):
    """Rewrite the one truncating expression of each transformers release to a float multiply (as on main):
    v4.52-v5.2: torch.as_tensor(spg, dtype=range_tensor.dtype) -> dtype float64;
    v5.3-v5.17: tokens_per_second * int(next(spg)) -> * float(next(spg)) and .long() after the arange multiply."""
    import inspect, textwrap, torch
    M = transformers.models.qwen2_5_vl.modeling_qwen2_5_vl
    reps = [('dtype=range_tensor.dtype', 'dtype=torch.float64'),
            ('tokens_per_second * int(next(second_per_grid_ts))', 'tokens_per_second * float(next(second_per_grid_ts))'),
            ('position_temporal = torch.arange(llm_grid_t, device=device) * time_interval',
             'position_temporal = (torch.arange(llm_grid_t, device=device) * time_interval).long()')]
    done = []
    for cname in dir(M):
        C = getattr(M, cname)
        if not (isinstance(C, type) and C.__module__ == M.__name__):
            continue
        for fname in ('get_rope_index', 'get_vision_position_ids'):
            if fname not in C.__dict__:
                continue
            src = textwrap.dedent(inspect.getsource(C.__dict__[fname]))
            new = src
            for a, b in reps:
                new = new.replace(a, b)
            if new == src:
                continue
            ns = {}
            exec(compile(new, f'<rope_fix {cname}.{fname}>', 'exec'), M.__dict__, ns)
            setattr(C, fname, ns[fname])
            done.append(f'{cname}.{fname}')
    if not done:
        print('[gen] rope-fix: nothing to patch (release already multiplies in float)', flush=True)
    else:
        print('[gen] rope-fix applied to', done, flush=True)
    return done


class RopeLogger:
    """Arms a forward-pre-hook on the text rotary embedding; records the temporal row of position_ids at video-token
    positions on the prefill call (seq len > 1) of the next generate()."""
    def __init__(self, model, video_token_id):
        self.vid = video_token_id; self.armed = False; self.cap = None; self.ids = None
        n = 0
        for mod in model.modules():
            if type(mod).__name__ in ('Qwen2_5_VLRotaryEmbedding', 'Qwen3VLTextRotaryEmbedding'):
                mod.register_forward_pre_hook(self.hook, with_kwargs=True); n += 1
        print(f'[gen] rope logger on {n} rotary module(s)', flush=True)

    def hook(self, mod, args, kwargs):
        if not self.armed:
            return
        pid = args[1] if len(args) > 1 else kwargs.get('position_ids')
        if pid is None or pid.shape[-1] <= 1:
            return
        self.cap = pid.detach().cpu(); self.armed = False

    def arm(self, input_ids, grid_thw=None):
        self.ids = input_ids.detach().cpu(); self.cap = None; self.armed = True
        self.grid = [int(x) for x in grid_thw[0].tolist()] if grid_thw is not None else None

    def summary(self):
        if self.cap is None:
            return {'captured': False}
        p = self.cap
        t = p[0, 0] if p.dim() == 3 else p[0]
        mask = self.ids[0] == self.vid
        tv = t[mask] if mask.shape[0] == t.shape[0] else t[-int(mask.sum()):]
        tv = tv.tolist()
        groups = None
        if self.grid and self.grid[0] > 0 and len(tv) % self.grid[0] == 0:  # tokens per frame group
            g = len(tv) // self.grid[0]
            groups = [tv[i * g] for i in range(self.grid[0])]
            assert all(len(set(tv[i * g:(i + 1) * g])) == 1 for i in range(self.grid[0])), 'temporal id varies inside a group'
        steps = [b - a for a, b in zip(groups, groups[1:])] if groups else None
        rel = [v - groups[0] for v in groups] if groups else None
        return {'captured': True, 'shape': list(p.shape), 'n_video_tokens': int(mask.sum()), 'grid_thw': self.grid,
                'n_unique_temporal': len(set(tv)), 'temporal_rel_first_groups': rel[:12] if rel else None,
                'steps_first': steps[:12] if steps else None, 'temporal_rel_last': rel[-1] if rel else None}


def prompt_text(it, P):
    q = it['query']
    if P.get('qclean') == 'timelens':  # TimeLens evaluation/utils.py: collapse whitespace, drop the trailing period
        q = re.sub(r'\s+', ' ', q).strip().strip('.').strip()
    return P['text'].replace('{q}', q).replace('{dur}', '%.2f' % it.get('dur', 0.0))


def prepare_llava(it, args, P, proc):
    """Uniform --frames over the whole video (lmms-eval / LLaVA-Video convention). -> same tuple as prepare()."""
    import decord, numpy as np
    vr = decord.VideoReader(it['path'], num_threads=1)
    total, vfps = len(vr), float(vr.get_avg_fps())
    idx = np.linspace(0, total - 1, min(args.frames, total)).round().astype(int)
    frames = vr.get_batch(idx.tolist()).asnumpy()  # (T, H, W, 3) uint8
    times = idx / vfps
    text = prompt_text(it, P)
    if args.time_instruction == 'on':
        text = LLAVA_TIME.format(dur=total / vfps, n=len(idx), times=','.join(f'{t:.2f}s' for t in times)) + '\n' + text
    vpart, tpart = {'type': 'video'}, {'type': 'text', 'text': text}
    msgs = [{'role': 'user', 'content': [tpart, vpart] if args.order == 'text_first' else [vpart, tpart]}]
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + P.get('assistant_prefix', '')
    meta = {'fps': vfps, 'total_num_frames': total, 'duration': total / vfps, 'video_backend': 'decord',
            'frames_indices': idx.tolist()}
    return chat, frames, meta, {}, int(len(idx)), float(len(idx) / (total / vfps))


def prepare(it, args, P, proc, fam):
    """-> (prompt_text, video_tensor, video_metadata_or_None, video_kwargs, frame_count, fps_used)."""
    if fam == 'llava':
        return prepare_llava(it, args, P, proc)
    from qwen_vl_utils import process_vision_info
    text = prompt_text(it, P)
    vpart = {'type': 'video', 'video': it['path'], 'fps': args.fps, 'total_pixels': args.total_pixels,
             'min_pixels': args.min_pixels, 'max_frames': args.max_frames}
    tpart = {'type': 'text', 'text': text}
    msgs = [{'role': 'user', 'content': [tpart, vpart] if args.order == 'text_first' else [vpart, tpart]}]
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + P.get('assistant_prefix', '')
    patch = 16 if fam == 'qwen3' else 14
    if fam == 'qwen3':
        _, vids, vkw = process_vision_info(msgs, image_patch_size=patch, return_video_kwargs=True, return_video_metadata=True)
        vid, meta = vids[0]
    else:
        _, vids, vkw = process_vision_info(msgs, image_patch_size=patch, return_video_kwargs=True)
        vid = vids[0]
        fps_v = vkw.get('fps', args.fps)
        fps_v = float(fps_v[0] if isinstance(fps_v, (list, tuple)) else fps_v)
        nfr = int(vid.shape[0])
        meta = {'fps': fps_v, 'total_num_frames': nfr, 'duration': nfr / fps_v, 'video_backend': 'decord',
                'frames_indices': list(range(nfr))}
    fps_used = vkw.get('fps', args.fps)
    fps_used = float(fps_used[0] if isinstance(fps_used, (list, tuple)) else fps_used)
    vkw = dict(vkw)
    if 'fps' in vkw:  # qwen_vl_utils returns [fps]; tf5 processors only accept a scalar
        vkw['fps'] = fps_used
    return chat, vid, meta, vkw, int(vid.shape[0]), fps_used


def video_duration(path):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        d = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 24.0)
        cap.release()
        return float(d)
    except Exception:
        return 0.0


def main():
    args = build_ap().parse_args()
    prompts = json.load(open(os.path.join(HERE, 'prompts.json'), encoding='utf-8'))
    if args.prompt not in prompts:
        raise SystemExit(f'[gen] unknown prompt {args.prompt!r}; known: {sorted(k for k in prompts if not k.startswith("_"))}')
    P = prompts[args.prompt]
    mnt = args.max_new_tokens or int(P['mnt'])
    fam = family_of(args.model)
    u = 32 if fam == 'qwen3' else 28
    if args.total_tokens:
        args.total_pixels = args.total_tokens * u * u
    if args.min_tokens:
        args.min_pixels = args.min_tokens * u * u
    items = load_items(args.dataset)[args.offset:(args.offset + args.n) if args.n else None]
    if args.backend == 'vllm' and args.video_meta == 'omit' and fam == 'qwen3':
        raise SystemExit('[gen] vllm: --video-meta omit is not defined for Qwen3-VL')
    # mech: HF + Qwen3-VL + omit = the README call minus video_metadata (frames identical, do_sample_frames=False)

    import torch
    import transformers
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    lib = {'torch': torch.__version__, 'transformers': transformers.__version__}
    rope_fix_done = []
    if args.rope_fix == 'float':
        if args.backend != 'hf' or fam != 'qwen25':
            raise SystemExit('[gen] --rope-fix float is defined for hf + Qwen2.5-VL only')
        rope_fix_done = apply_rope_fix(transformers)
    rope_log = open(args.out + '.rope.jsonl', 'w', encoding='utf-8') if args.log_rope else None

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    part = args.out + '.partial.jsonl'
    done = {}
    if os.path.exists(part):
        for line in open(part, encoding='utf-8'):
            try:
                r = json.loads(line); done[int(r['qid'])] = r
            except Exception:
                pass  # torn last line after a kill
    todo = [it for it in items if int(it['qid']) not in done]
    print(f'[gen] {args.dataset} n={len(items)} resume={len(done)} todo={len(todo)} fam={fam} backend={args.backend} '
          f'prompt={args.prompt} order={args.order} fps={args.fps} total_pixels={args.total_pixels} meta={args.video_meta} lib={lib}', flush=True)
    pf = open(part, 'a', encoding='utf-8')
    t0 = time.time()

    def emit(it, raw, nfr, fps_used, n_in, n_out):
        r = {'qid': it['qid'], 'video': it['video'], 'query': it['query'], 'gs': it['gs'], 'ge': it['ge'],
             'dur': it.get('dur') or video_duration(it['path']), 'raw': raw, 'nframes': nfr, 'fps_used': fps_used,
             'n_in_tokens': n_in, 'n_out_tokens': n_out}
        done[int(it['qid'])] = r
        pf.write(json.dumps(r, ensure_ascii=False) + '\n'); pf.flush()

    def prefetched(seq):
        """Yield (item, prepare(item)) in order while --prefetch threads decode the videos ahead of the GPU."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, args.prefetch)) as ex:
            q = deque()
            for it in seq:
                q.append((it, ex.submit(prepare, it, args, P, proc, fam)))
                if len(q) > 2 * args.prefetch:
                    head = q.popleft(); yield head[0], head[1].result()
            while q:
                head = q.popleft(); yield head[0], head[1].result()

    if args.backend == 'hf':
        from transformers import AutoModelForImageTextToText
        tf_major = int(transformers.__version__.split('.')[0])
        dkw = {'dtype': torch.bfloat16} if tf_major >= 5 else {'torch_dtype': torch.bfloat16}  # tf4 only knows torch_dtype
        model = AutoModelForImageTextToText.from_pretrained(args.model, device_map={'': 0}, **dkw).eval()
        rl = RopeLogger(model, model.config.video_token_id) if args.log_rope else None
        rp_kw = {} if args.repetition_penalty is None else {'repetition_penalty': args.repetition_penalty}
        gen_cfg_rp = getattr(model.generation_config, 'repetition_penalty', None)
        print(f'[gen] generation_config.repetition_penalty={gen_cfg_rp} override={rp_kw}', flush=True)
        for j, (it, prep) in enumerate(prefetched(todo)):
            chat, vid, meta, vkw, nfr, fps_used = prep
            if fam == 'llava':  # frames are already sampled; the processor must not resample them
                inputs = proc(text=[chat], videos=[vid], do_sample_frames=False, return_tensors='pt')
            elif fam == 'qwen3' and args.video_meta == 'omit':
                kw3 = dict(vkw); kw3['do_sample_frames'] = False
                inputs = proc(text=[chat], videos=[vid], do_resize=False, return_tensors='pt', **kw3)
            elif fam == 'qwen3':
                inputs = proc(text=[chat], videos=[vid], video_metadata=[meta], do_resize=False, return_tensors='pt', **vkw)
            elif args.video_meta == 'pass' and tf_major >= 5:
                inputs = proc(text=[chat], videos=[vid], video_metadata=[meta], do_sample_frames=False, padding=True, return_tensors='pt')
            else:  # Qwen2.5-VL README call: fps travels only as a processor kwarg
                inputs = proc(text=[chat], videos=[vid], padding=True, return_tensors='pt', **vkw)
            if j == 0:
                print('[gen] first item: nframes', nfr, 'fps_used', fps_used, 'second_per_grid_ts', inputs.get('second_per_grid_ts'),
                      'video_grid_thw', inputs.get('video_grid_thw'), flush=True)
            inputs = inputs.to(model.device)
            logging_now = rl is not None and j < args.log_rope
            if logging_now:
                rl.arm(inputs['input_ids'], inputs.get('video_grid_thw'))
            with torch.no_grad():
                if args.temperature > 0:
                    torch.manual_seed(args.seed * 100003 + int(it['qid']))  # per-item seed: resumable and order-free
                    out = model.generate(**inputs, max_new_tokens=mnt, do_sample=True, temperature=args.temperature,
                                         top_p=args.top_p, use_cache=True, **rp_kw)
                else:
                    out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False, use_cache=True, **rp_kw)
            gen = out[0, inputs['input_ids'].shape[1]:]
            if logging_now:
                try:
                    s = rl.summary()
                except Exception as e:  # logging must never kill a cell
                    s = {'error': repr(e)}
                spg = inputs.get('second_per_grid_ts')
                s.update({'qid': it['qid'], 'video': it['video'], 'nframes': nfr, 'fps_used': fps_used,
                          'second_per_grid_ts': spg.tolist() if hasattr(spg, 'tolist') else spg,
                          'tokens_per_second': getattr(getattr(model.config, 'vision_config', None), 'tokens_per_second', None),
                          'rope_fix': args.rope_fix, 'video_meta': args.video_meta, 'transformers': transformers.__version__})
                if fam == 'qwen3':
                    txt = proc.decode(inputs['input_ids'][0], skip_special_tokens=False)
                    s['timestamps_text'] = re.findall(r'<[0-9.]+ seconds>', txt)
                rope_log.write(json.dumps(s) + '\n'); rope_log.flush()
                print('[gen] rope-log', json.dumps(s)[:900], flush=True)
            emit(it, proc.decode(gen, skip_special_tokens=True), nfr, fps_used, int(inputs['input_ids'].shape[1]), int(gen.shape[0]))
            if (j + 1) % 25 == 0:
                print(f'  [gen] {j+1}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
    else:
        # greedy decoding never needs FlashInfer's top-k/top-p sampler, whose JIT build wants nvcc (absent on our machine)
        os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, limit_mm_per_prompt={'video': 1, 'image': 0}, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=args.max_model_len, seed=args.seed)
        sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=mnt)
        reqs, info, ndone = [], [], 0

        def flush():
            nonlocal reqs, info, ndone
            if not reqs:
                return
            if args.temperature > 0:  # per-item seed, so a sampled cell does not depend on batching or resume point
                sps = [SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=mnt,
                                      seed=args.seed * 100003 + int(it['qid'])) for it, _, _ in info]
                outs = llm.generate(reqs, sps, use_tqdm=False)
            else:
                outs = llm.generate(reqs, sp, use_tqdm=False)
            for (it, nfr, fps_used), o in zip(info, outs):
                emit(it, o.outputs[0].text, nfr, fps_used, len(o.prompt_token_ids), len(o.outputs[0].token_ids))
            ndone += len(reqs); reqs, info = [], []
            print(f'  [gen] {ndone}/{len(todo)} {time.time()-t0:.0f}s', flush=True)

        for it, prep in prefetched(todo):
            chat, vid, meta, vkw, nfr, fps_used = prep
            if fam == 'llava':
                mm, kw = {'video': [vid]}, {}
            elif fam == 'qwen3' or args.video_meta == 'pass':
                mm = {'video': [(vid, meta)]}
                kw = dict(vkw); kw['do_sample_frames'] = False
            else:
                mm, kw = {'video': [vid]}, dict(vkw)
            reqs.append({'prompt': chat, 'multi_modal_data': mm, 'mm_processor_kwargs': kw})
            info.append((it, nfr, fps_used))
            if len(reqs) >= args.batch:
                flush()
        flush()
    pf.close()
    if rope_log:
        rope_log.close()

    rows = [done[int(it['qid'])] for it in items]
    json.dump(rows, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False)
    meta = {'instrument': 'vtg_gen.py', 'instrument_sha16': sha16_file(os.path.abspath(__file__)),
            'prompts_sha16': sha16_file(os.path.join(HERE, 'prompts.json')), 'prompt_text': P['text'],
            'args': vars(args), 'max_new_tokens': mnt, 'family': fam, 'lib': lib, 'rope_fix_patched': rope_fix_done,
            'evaluator': 'code_dev_confounds (v2.2 + mech --rope-fix/--log-rope/qwen3 hf omit + --repetition-penalty)',
            'hf_generation_config_repetition_penalty': gen_cfg_rp if args.backend == 'hf' else None,
            'video_reader': os.environ.get('FORCE_QWENVL_VIDEO_READER'),
            'dataset_ann_sha16': sha16_file(DATASETS[args.dataset][1]), 'n_rows': len(rows),
            'elapsed_s': round(time.time() - t0, 1), 
            'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    json.dump(meta, open(args.out + '.meta.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'[gen] DONE n={len(rows)} elapsed={time.time()-t0:.0f}s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
