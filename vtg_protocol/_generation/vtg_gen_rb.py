#!/usr/bin/env python3
"""vtg_gen.py - generation-only VTG evaluator for the VTG protocol study.

Every presentation / protocol factor is a flag, so one cell of the design = one invocation:
  --backend hf|vllm        inference engine (hf runs under whatever transformers the venv has)
  --prompt NAME            template from prompts.json
  --order video_first|text_first
  --fps / --total-pixels / --max-frames / --min-pixels   visual budget
  --video-meta pass|omit   pass = hand the processor explicit video metadata (fps, frame count), as the
                           ICLR tf5 evaluator does; omit = the older README call (fps only as a kwarg),
                           which newer transformers may silently ignore.
  --temperature / --top-p / --seed   decoding (v2.2); default greedy, identical to v2/v2.1
Rows keep the FULL raw output; parsing and scoring live in vtg_score.py, so parser choice costs no GPU.
Writes <out>.partial.jsonl while running (resumable), then <out> (json list) and <out>.meta.json.

Rebuttal copy (vtg_gen_rb.py). Every new flag defaults to the frozen behaviour:
  prompts: prompts.json, then prompts_rebuttal.json (same dir or ../code_rebuttal) on top; optional 'system' field
  --max-pixels N             per-frame pixel cap (qwen-vl-utils max_pixels); --total-pixels 0 / --min-pixels 0 omit the key
  --repetition-penalty / --top-k / --gen-config greedy|checkpoint
  --save-logprobs            per-token logprobs of the generated tokens (VideoAuto-R1 'auto' mode)
  VTG_CANARY_DIR / VTG_QVH_VIDEOS override the canary and QVHighlights paths.
"""
import argparse, hashlib, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
# qwen_vl_utils picks the first importable reader (torchcodec > decord > torchvision), so the decoder silently differs
# between venvs; pin it for every backend unless a run sets it on purpose.
os.environ.setdefault('FORCE_QWENVL_VIDEO_READER', 'decord')
ROOT = os.environ.get('VTG_DATA_ROOT', 'datasets')
DATASETS = {
    # name: (loader kind, annotation path, video dir)
    'charades_sta': ('sta_txt', f'{ROOT}/charades_sta/anno/charades_sta_test.txt', f'{ROOT}/charades_sta/Charades_v1_480'),
    'charades_tl': ('timelens', f'{ROOT}/TimeLens-Bench/charades-timelens.json', f'{ROOT}/charades_sta/Charades_v1_480'),
    'qvh_tl': ('timelens', f'{ROOT}/TimeLens-Bench/qvhighlights-timelens.json',
               os.environ.get('VTG_QVH_VIDEOS', 'datasets/qvhighlights/videos')),
    # synthetic timing check (make_canary.py): known red-screen span inside looped Charades footage
    'canary': ('timelens', os.environ.get('VTG_CANARY_DIR', 'datasets/canary') + '/canary.json',
               os.environ.get('VTG_CANARY_DIR', 'datasets/canary') + '/videos'),
    # E3: fixed 1,000-query ActivityNet Captions val_2 subset (data_e3/select_anet.py, seed 20261125)
    'anet_cap': ('timelens', f'{ROOT}/anet_cap/anet_cap_e3_1k.json', f'{ROOT}/anet_cap/videos'),
}


def load_prompts():
    P = json.load(open(os.path.join(HERE, 'prompts.json'), encoding='utf-8'))
    for p in (os.path.join(HERE, 'prompts_rebuttal.json'), os.path.join(HERE, '..', 'code_rebuttal', 'prompts_rebuttal.json')):
        if os.path.exists(p):
            P.update({k: v for k, v in json.load(open(p, encoding='utf-8')).items() if not k.startswith('_')})
            return P, p
    return P, None


def with_system(msgs, P):
    if P.get('system'):
        return [{'role': 'system', 'content': [{'type': 'text', 'text': P['system']}]}] + msgs
    return msgs


def sha16_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]


def load_items(name):
    kind, ann, vdir = DATASETS[name]
    items = []
    if kind == 'sta_txt':  # line order = qid, identical to the ICLR loader (12p4a load_set_a)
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
    ap.add_argument('--order', choices=['video_first', 'text_first', 'text_both', 'tmpl_both', 'foil_both'],
                    default='video_first')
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
    ap.add_argument('--max-pixels', type=int, default=None, help='per-frame pixel cap passed as max_pixels (default: not passed)')
    ap.add_argument('--repetition-penalty', type=float, default=1.0)
    ap.add_argument('--top-k', type=int, default=None, help='None = engine default (hf: off under greedy; vllm: -1)')
    ap.add_argument('--gen-config', choices=['greedy', 'checkpoint'], default='greedy',
                    help="checkpoint = no sampling arguments; the checkpoint's generation_config.json decides")
    ap.add_argument('--save-logprobs', action='store_true')
    return ap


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
    msgs = with_system([{'role': 'user', 'content': order_content(args.order, vpart, tpart)}], P)
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + P.get('assistant_prefix', '')
    meta = {'fps': vfps, 'total_num_frames': total, 'duration': total / vfps, 'video_backend': 'decord',
            'frames_indices': idx.tolist()}
    return chat, frames, meta, {}, int(len(idx)), float(len(idx) / (total / vfps))


FOIL_EVENT = 'the event described below'  # G8 tmpl_both: the template before the video, with no event in it


def lead_text(it, args, P):
    """G8 probes (2026-11-27): the text placed before the video. tmpl_both = the template with the event replaced by
    FOIL_EVENT; foil_both = the template with the query of another video (it['foil_q'], set in main)."""
    if args.order == 'tmpl_both':
        return prompt_text(dict(it, query=FOIL_EVENT), P)
    if args.order == 'foil_both':
        return prompt_text(dict(it, query=it['foil_q']), P)
    return None


def order_content(order, vpart, tpart, lead=None):
    """video_first / text_first as before; text_both (O4 probe) = query, video, then the same query again;
    tmpl_both / foil_both (G8 probes) = lead text (see lead_text), video, then the item's own prompt."""
    if order == 'text_first':
        return [tpart, vpart]
    if order == 'text_both':
        return [tpart, vpart, dict(tpart)]
    if order in ('tmpl_both', 'foil_both'):
        return [{'type': 'text', 'text': lead}, vpart, tpart]
    return [vpart, tpart]


def set_foils(all_items, items):
    """foil_both: the query of the item half the dataset ahead, skipping items of the same video (fixed, slice-free)."""
    n = len(all_items)
    pos = {int(x['qid']): i for i, x in enumerate(all_items)}
    for it in items:
        j = (pos[int(it['qid'])] + n // 2) % n
        while all_items[j]['video'] == it['video']:
            j = (j + 1) % n
        it['foil_q'], it['foil_qid'] = all_items[j]['query'], int(all_items[j]['qid'])


def prepare(it, args, P, proc, fam):
    """-> (prompt_text, video_tensor, video_metadata_or_None, video_kwargs, frame_count, fps_used)."""
    if fam == 'llava':
        return prepare_llava(it, args, P, proc)
    from qwen_vl_utils import process_vision_info
    text = prompt_text(it, P)
    vpart = {'type': 'video', 'video': it['path'], 'fps': args.fps, 'max_frames': args.max_frames}
    if args.total_pixels:  # 0 = omit, library default applies
        vpart['total_pixels'] = args.total_pixels
    if args.min_pixels:
        vpart['min_pixels'] = args.min_pixels
    if args.max_pixels:
        vpart['max_pixels'] = args.max_pixels
    tpart = {'type': 'text', 'text': text}
    msgs = with_system([{'role': 'user', 'content': order_content(args.order, vpart, tpart, lead_text(it, args, P))}], P)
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


def patch_processor_cache():
    """vLLM 0.11 builds the HF processor through an lru_cache whose key includes the request's mm_processor_kwargs.
    Our per-video fps made every request a cache miss, so the processor (tokenizer included) was rebuilt for every
    request: ~90% of the main thread, which serialises all requests. The same kwargs are passed again to the processor
    call (call_hf_processor), where they take effect, so construction can ignore fps. VTG_NO_PROC_CACHE_PATCH=1 turns
    this off (equivalence check: tools/proc_cache_check.py).
    vLLM 0.30 needs no patch: cached_get_processor_without_dynamic_kwargs already drops every per-call processor kwarg
    (fps, do_sample_frames, video_metadata, ...) before the cache lookup, so the processor is built twice per process
    and then reused; its code path is left untouched (check: tools/proc_cache_check_v030.py)."""
    if os.environ.get('VTG_NO_PROC_CACHE_PATCH') == '1':
        return False
    try:
        import vllm.transformers_utils.processor as vtp
        orig = vtp.cached_get_processor
    except Exception:  # other vLLM versions: leave untouched
        return False
    if hasattr(vtp, 'cached_get_processor_without_dynamic_kwargs'):  # vLLM >= 0.30: cache key already ignores fps
        return False
    if getattr(orig, '_vtg_patched', False):
        return True

    def cached(*a, **kw):
        kw.pop('fps', None)
        return orig(*a, **kw)
    cached._vtg_patched = True
    vtp.cached_get_processor = cached
    return True


def main():
    args = build_ap().parse_args()
    prompts, prompts_rb = load_prompts()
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
    all_items = load_items(args.dataset)
    items = all_items[args.offset:(args.offset + args.n) if args.n else None]
    if args.order == 'foil_both':
        set_foils(all_items, items)
    if args.order in ('tmpl_both', 'foil_both') and fam == 'llava':
        raise SystemExit('[gen] G8 orders are defined for the Qwen families only')
    if args.gen_config == 'checkpoint' and args.temperature > 0:
        raise SystemExit('[gen] --gen-config checkpoint takes decoding from the checkpoint; drop --temperature')
    if args.backend == 'hf' and args.video_meta == 'omit' and fam == 'qwen3':
        raise SystemExit('[gen] --video-meta omit is only defined for Qwen2.5-VL (Qwen3-VL needs metadata for its timestamps)')

    import torch
    import transformers
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    lib = {'torch': torch.__version__, 'transformers': transformers.__version__}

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

    def emit(it, raw, nfr, fps_used, n_in, n_out, tok=None, lp=None):
        r = {'qid': it['qid'], 'video': it['video'], 'query': it['query'], 'gs': it['gs'], 'ge': it['ge'],
             'dur': it.get('dur') or video_duration(it['path']), 'raw': raw, 'nframes': nfr, 'fps_used': fps_used,
             'n_in_tokens': n_in, 'n_out_tokens': n_out}
        if args.save_logprobs:
            r['gen_token_ids'], r['gen_logprobs'] = tok, lp
        if 'foil_qid' in it:
            r['foil_qid'] = it['foil_qid']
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
        for j, (it, prep) in enumerate(prefetched(todo)):
            chat, vid, meta, vkw, nfr, fps_used = prep
            if fam == 'llava':  # frames are already sampled; the processor must not resample them
                inputs = proc(text=[chat], videos=[vid], do_sample_frames=False, return_tensors='pt')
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
            extra = {}
            if args.repetition_penalty != 1.0:
                extra['repetition_penalty'] = args.repetition_penalty
            if args.top_k is not None:
                extra['top_k'] = args.top_k
            if args.save_logprobs:
                extra.update(return_dict_in_generate=True, output_scores=True)
            with torch.no_grad():
                if args.gen_config == 'checkpoint':
                    torch.manual_seed(args.seed * 100003 + int(it['qid']))
                    out = model.generate(**inputs, max_new_tokens=mnt, use_cache=True, **extra)
                elif args.temperature > 0:
                    torch.manual_seed(args.seed * 100003 + int(it['qid']))  # per-item seed: resumable and order-free
                    out = model.generate(**inputs, max_new_tokens=mnt, do_sample=True, temperature=args.temperature,
                                         top_p=args.top_p, use_cache=True, **extra)
                else:
                    out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False, use_cache=True, **extra)
            seqs = out.sequences if args.save_logprobs else out
            gen = seqs[0, inputs['input_ids'].shape[1]:]
            tok = lp = None
            if args.save_logprobs:
                tok = gen.tolist()
                lp = [float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(out.scores, tok)]
            emit(it, proc.decode(gen, skip_special_tokens=True), nfr, fps_used, int(inputs['input_ids'].shape[1]), int(gen.shape[0]),
                 tok, lp)
            if (j + 1) % 25 == 0:
                print(f'  [gen] {j+1}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
    else:
        # greedy decoding never needs FlashInfer's top-k/top-p sampler, whose JIT build wants nvcc (absent on GPU)
        os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
        from vllm import LLM, SamplingParams
        print(f'[gen] processor cache patch: {patch_processor_cache()}', flush=True)
        lkw ={'generation_config': 'auto'} if args.gen_config == 'checkpoint' else {}
        llm = LLM(model=args.model, limit_mm_per_prompt={'video': 1, 'image': 0}, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=args.max_model_len, seed=args.seed, **lkw)
        skw = {'repetition_penalty': args.repetition_penalty}
        if args.top_k is not None:
            skw['top_k'] = args.top_k
        if args.save_logprobs:
            skw['logprobs'] = 0
        if args.gen_config == 'checkpoint':
            sp = llm.get_default_sampling_params()
            sp.max_tokens = mnt
            if args.save_logprobs:
                sp.logprobs = 0
        else:
            sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=mnt, **skw)
        reqs, info, ndone = [], [], 0

        def flush():
            nonlocal reqs, info, ndone
            if not reqs:
                return
            if args.temperature > 0 and args.gen_config == 'greedy':  # per-item seed: independent of batching / resume point
                sps = [SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=mnt,
                                      seed=args.seed * 100003 + int(it['qid']), **skw) for it, _, _ in info]
                outs = llm.generate(reqs, sps, use_tqdm=False)
            else:
                outs = llm.generate(reqs, sp, use_tqdm=False)
            for (it, nfr, fps_used), o in zip(info, outs):
                tok = lp = None
                if args.save_logprobs:
                    tok = list(o.outputs[0].token_ids)
                    lp = [float(d[t].logprob) if d and t in d else None for d, t in zip(o.outputs[0].logprobs or [], tok)]
                emit(it, o.outputs[0].text, nfr, fps_used, len(o.prompt_token_ids), len(o.outputs[0].token_ids), tok, lp)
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

    rows = [done[int(it['qid'])] for it in items]
    json.dump(rows, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False)
    gcfg = None
    try:
        gcfg = json.load(open(os.path.join(args.model, 'generation_config.json')))
    except Exception:
        pass
    meta = {'instrument': 'vtg_gen_rb.py', 'instrument_sha16': sha16_file(os.path.abspath(__file__)),
            'prompts_sha16': sha16_file(os.path.join(HERE, 'prompts.json')),
            'prompts_rebuttal_sha16': sha16_file(prompts_rb) if prompts_rb else None, 'prompt_text': P['text'],
            'system_prompt': P.get('system'), 'assistant_prefix': P.get('assistant_prefix'),
            'checkpoint_generation_config': gcfg, 'sampling': str(sp) if args.backend == 'vllm' else None,
            'args': vars(args), 'max_new_tokens': mnt, 'family': fam, 'lib': lib,
            'video_reader': os.environ.get('FORCE_QWENVL_VIDEO_READER'),
            'dataset_ann_sha16': sha16_file(DATASETS[args.dataset][1]), 'n_rows': len(rows),
            'elapsed_s': round(time.time() - t0, 1), 
            'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    json.dump(meta, open(args.out + '.meta.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'[gen] DONE n={len(rows)} elapsed={time.time()-t0:.0f}s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
