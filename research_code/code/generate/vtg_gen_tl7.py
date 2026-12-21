#!/usr/bin/env python3
"""vtg_gen_tl7.py - TimeLens-7B own evaluation protocol (and the same protocol for its base), HF backend only.

Same CLI and output format as code/vtg_gen_rb.py (rows: qid, video, query, gs, ge, dur, raw, nframes, fps_used,
n_in_tokens, n_out_tokens; <out>.partial.jsonl while running, then <out> and <out>.meta.json), so e1_cells.cell()
and score_cells.py work unchanged. vtg_gen_rb.py is imported read-only for datasets, prompts and the argument parser.

Reproduces TimeLens @271519a5 evaluation/eval_dataloader.py + evaluation/utils.py:
  --mode tl7        input construction of the 'timelens-7b' branch (utils.py:52-81): one video element
                    {fps, min_pixels, total_pixels} (no max_frames key), process_vision_info(return_video_metadata=True),
                    and the checkpoint's TimeLensProcessor (processing_timelens.py, pinned by sha256 below), which
                    overwrites every odd frame with the preceding even frame, turns each 2-frame temporal patch into one
                    image and writes '<t>.1fs: ' before each image (t = frames_indices[::2] / original fps).
                    --processor DIR selects the processor; the base model is run with TimeLens-7B's processor so that
                    both checkpoints get byte-identical inputs.
  --mode repo_base  what the same repo does for a plain Qwen2.5-VL checkpoint ('qwen2' branch, utils.py:104-116):
                    standard processor, process_vision_info(return_video_kwargs=True) -> fps kwarg (video tokens + MRoPE).
Both: AutoProcessor/processor loaded with padding_side='left', do_resize=False (eval_dataloader.py:72-77);
generate(do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=512) (eval_dataloader.py:109-116), so
the checkpoint's generation_config still contributes repetition_penalty (1.05 for both checkpoints); batch_decode with
skip_special_tokens=True, clean_up_tokenization_spaces=False (:122-126). Raw answers only; their rounding to whole seconds
(:137-145) is a scoring rule and is not applied here.
usage: python vtg_gen_tl7.py --model DIR --out OUT.json --dataset charades_sta --n 8 --backend hf --mode tl7 \
         --prompt timelens7b_own --order video_first --fps 2 --min-tokens 64 --total-tokens 14336 --max-new-tokens 512
"""
import contextlib, hashlib, importlib.util, json, os, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vtg_gen_rb as G  # noqa: E402  (sets FORCE_QWENVL_VIDEO_READER=decord unless already set)

# TimeLens-7B @1740e2694669a4d03549454ed4af1cd740769f4f processing_timelens.py (read before use)
TL7_PROC_SHA256 = 'c0ed41e263b3db57178de331715e09281cd51cf3ba5aa1aa02a2410a72925c01'


def sha256_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def load_tl7_processor(pdir):
    """The checkpoint's TimeLensProcessor, imported from the pinned file instead of trust_remote_code (same class)."""
    f = os.path.join(pdir, 'processing_timelens.py')
    got = sha256_file(f)
    if got != TL7_PROC_SHA256:
        raise SystemExit(f'[tl7] {f} sha256 {got} != pinned {TL7_PROC_SHA256}; read the new code before using it')
    spec = importlib.util.spec_from_file_location('processing_timelens_pinned', f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TimeLensProcessor.from_pretrained(pdir, padding_side='left', do_resize=False)


def build_ap():
    ap = G.build_ap()
    ap.add_argument('--mode', choices=['tl7', 'repo_base'], default='tl7')
    ap.add_argument('--processor', default=None, help='processor directory (default: --model)')
    ap.add_argument('--attn', choices=['auto', 'sdpa', 'flash_attention_2', 'eager'], default='auto',
                    help='auto = flash_attention_2 (as the repo) if flash_attn is importable, else sdpa')
    ap.add_argument('--video-dir', default=None, help='override the dataset video directory')
    ap.add_argument('--device', default='0', help="'0' = first visible GPU (the repo's device_map='auto' on one card); 'cpu' for checks only")
    ap.set_defaults(max_frames=0)  # 0 = no max_frames key (repo default: qwen-vl-utils FPS_MAX_FRAMES=768)
    return ap


def load_processor(args):
    pdir = args.processor or args.model
    if args.mode == 'tl7':
        return load_tl7_processor(pdir)
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(pdir, padding_side='left', do_resize=False)


_TL = threading.local()
_LOAD_LOCK = threading.Lock()  # processor construction one thread at a time; the use is lock-free


def thread_processor(args):
    p = getattr(_TL, 'proc', None)
    if p is None:
        with _LOAD_LOCK:
            p = _TL.proc = load_processor(args)
    return p


def make_inputs_tl(it, args, P):
    """make_inputs() with the calling thread's own processor (same file, same arguments as the main one) instead of one
    processor shared under a lock: the CPU work of the prefetch threads overlaps and no fast tokenizer is shared.
    Also returns the video duration, so that it is read off the main loop. Outputs unchanged
    (tools/e2tl7_equiv_check.py compares the inputs tensor by tensor with the old shared-processor path)."""
    inputs, nfr, fps_used, ts = make_inputs(it, args, P, thread_processor(args), contextlib.nullcontext())
    return inputs, nfr, fps_used, ts, it.get('dur') or G.video_duration(it['path'])


def make_inputs(it, args, P, proc, lock):
    """-> (BatchFeature, nframes sampled, sample fps, interleaved timestamps or None)."""
    from qwen_vl_utils import process_vision_info
    vpart = {'type': 'video', 'video': it['path'], 'min_pixels': args.min_pixels, 'total_pixels': args.total_pixels,
             'fps': args.fps}
    if args.max_frames:
        vpart['max_frames'] = args.max_frames
    if args.max_pixels:
        vpart['max_pixels'] = args.max_pixels
    tpart = {'type': 'text', 'text': G.prompt_text(it, P)}
    msgs = G.with_system([{'role': 'user', 'content': G.order_content(args.order, vpart, tpart)}], P)
    if args.mode == 'tl7':
        images, videos = process_vision_info(msgs, return_video_metadata=True)
        md = videos[0][1]
        ts = [i / md['fps'] for i in md['frames_indices'][::2]]
        vkw = {}
        nfr = len(md['frames_indices'])
        sample_fps = nfr / max(md['total_num_frames'], 1e-6) * md['fps']  # = qwen-vl-utils' sample_fps
    else:  # literal 'qwen2' branch: video_kwargs = {'do_sample_frames': False, 'fps': [sample_fps]}
        images, videos, vkw = process_vision_info(msgs, return_video_kwargs=True)
        nfr, sample_fps, ts = int(videos[0].shape[0]), float(vkw['fps'][0]), None
    with lock:  # one fast tokenizer shared by the prefetch threads
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + P.get('assistant_prefix', '')
        inputs = proc(text=[chat], images=images, videos=videos, padding=True, return_tensors='pt', **vkw)
    return inputs, nfr, float(sample_fps), ts


def main():
    args = build_ap().parse_args()
    if args.backend != 'hf':
        raise SystemExit('[tl7] HF backend only (the TimeLens processor builds image inputs vLLM does not take)')
    prompts, prompts_rb = G.load_prompts()
    P = prompts[args.prompt]
    mnt = args.max_new_tokens or int(P['mnt'])
    if G.family_of(args.model) != 'qwen25':
        raise SystemExit('[tl7] Qwen2.5-VL checkpoints only')
    if args.total_tokens:
        args.total_pixels = args.total_tokens * 28 * 28
    if args.min_tokens:
        args.min_pixels = args.min_tokens * 28 * 28
    items = G.load_items(args.dataset)
    if args.video_dir:
        for it in items:
            it['path'] = os.path.join(args.video_dir, it['video'])
    items = items[args.offset:(args.offset + args.n) if args.n else None]

    import torch, transformers
    from transformers import AutoModelForImageTextToText
    pdir = args.processor or args.model
    proc = load_processor(args)
    lib = {'torch': torch.__version__, 'transformers': transformers.__version__}
    attn = args.attn
    if attn == 'auto':
        attn = 'flash_attention_2' if importlib.util.find_spec('flash_attn') else 'sdpa'

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    part = args.out + '.partial.jsonl'
    done = {}
    if os.path.exists(part):
        for line in open(part, encoding='utf-8'):
            try:
                r = json.loads(line); done[int(r['qid'])] = r
            except Exception:
                pass
    todo = [it for it in items if int(it['qid']) not in done]
    print(f'[tl7] {args.dataset} n={len(items)} resume={len(done)} todo={len(todo)} mode={args.mode} processor={pdir} '
          f'({type(proc).__name__}) prompt={args.prompt} order={args.order} fps={args.fps} min_pixels={args.min_pixels} '
          f'total_pixels={args.total_pixels} attn={attn} lib={lib}', flush=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation=attn,
                                                        device_map={'': 'cpu' if args.device == 'cpu' else int(args.device)}).eval()
    gcfg_eff = model.generation_config.to_dict()
    pf = open(part, 'a', encoding='utf-8')
    t0 = time.time()
    first = {}

    def prefetched(seq):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, args.prefetch)) as ex:
            q = deque()
            for it in seq:
                q.append((it, ex.submit(make_inputs_tl, it, args, P)))
                if len(q) > 2 * args.prefetch:
                    head = q.popleft(); yield head[0], head[1].result()
            while q:
                head = q.popleft(); yield head[0], head[1].result()

    for j, (it, (inputs, nfr, fps_used, ts, dur)) in enumerate(prefetched(todo)):
        if j == 0:
            txt = proc.tokenizer.decode(inputs['input_ids'][0])
            short = txt.replace('<|image_pad|>', '')
            first = {'qid': it['qid'], 'nframes_sampled': nfr, 'n_images': None if ts is None else len(ts),
                     'timestamps': ts, 'prompt_without_pad_tokens': short,
                     'image_grid_thw_head': inputs['image_grid_thw'][:3].tolist() if 'image_grid_thw' in inputs else None,
                     'video_grid_thw': inputs['video_grid_thw'].tolist() if 'video_grid_thw' in inputs else None,
                     'second_per_grid_ts': inputs['second_per_grid_ts'].tolist() if 'second_per_grid_ts' in inputs else None}
            print('[tl7] first item:', json.dumps({k: v for k, v in first.items() if k != 'prompt_without_pad_tokens'}),
                  '\n[tl7] prompt (pads removed):', short[:1500], flush=True)
        inputs = inputs.to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=mnt)
        n_in = int(inputs['input_ids'].shape[1])
        gen = out[0, n_in:]
        raw = proc.batch_decode([gen], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        r = {'qid': it['qid'], 'video': it['video'], 'query': it['query'], 'gs': it['gs'], 'ge': it['ge'],
             'dur': dur, 'raw': raw, 'nframes': nfr, 'fps_used': fps_used,
             'n_in_tokens': n_in, 'n_out_tokens': int(gen.shape[0])}
        done[int(it['qid'])] = r
        pf.write(json.dumps(r, ensure_ascii=False) + '\n'); pf.flush()
        if (j + 1) % 25 == 0:
            print(f'  [tl7] {j+1}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
    pf.close()

    rows = [done[int(it['qid'])] for it in items]
    json.dump(rows, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False)
    gcfg = None
    try:
        gcfg = json.load(open(os.path.join(args.model, 'generation_config.json')))
    except Exception:
        pass
    pfile = os.path.join(pdir, 'processing_timelens.py')
    meta = {'instrument': 'vtg_gen_tl7.py', 'instrument_sha16': G.sha16_file(os.path.abspath(__file__)),
            'vtg_gen_rb_sha16': G.sha16_file(os.path.abspath(G.__file__)),
            'prompts_sha16': G.sha16_file(os.path.join(os.path.dirname(os.path.abspath(G.__file__)), 'prompts.json')),
            'prompts_rebuttal_sha16': G.sha16_file(prompts_rb) if prompts_rb else None, 'prompt_text': P['text'],
            'system_prompt': P.get('system'), 'mode': args.mode, 'processor_dir': pdir,
            'processor_class': type(proc).__name__,
            'processing_timelens_sha256': sha256_file(pfile) if os.path.exists(pfile) else None,
            'attn_implementation': attn, 'checkpoint_generation_config': gcfg, 'effective_generation_config': gcfg_eff,
            'generate_call': 'do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=%d' % mnt,
            'first_item': first, 'args': vars(args), 'max_new_tokens': mnt, 'family': 'qwen25', 'lib': lib,
            'video_reader': os.environ.get('FORCE_QWENVL_VIDEO_READER'),
            'dataset_ann_sha16': G.sha16_file(G.DATASETS[args.dataset][1]), 'n_rows': len(rows),
            'elapsed_s': round(time.time() - t0, 1), 
            'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    json.dump(meta, open(args.out + '.meta.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'[tl7] DONE n={len(rows)} elapsed={time.time()-t0:.0f}s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
