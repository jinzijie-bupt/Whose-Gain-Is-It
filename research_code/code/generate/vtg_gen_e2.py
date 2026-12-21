#!/usr/bin/env python3
"""vtg_gen_e2.py - E2: do the library clock errors found in the Qwen-VL pipelines transfer to other model families?

Same CLI style and output format as ../code/vtg_gen_rb.py (rows {qid, video, query, gs, ge, dur, raw, nframes, fps_used,
...}, <out>.partial.jsonl while running, <out> json list, <out>.meta.json); datasets and prompt registry are imported from
it. One invocation = one cell = (--family, --cond, --dataset, --prompt). HF transformers only, greedy decoding.

--family  glm41v      GLM-4.1V-9B-Thinking   text timestamps written by Glm4vProcessor from video metadata
          vllama3     VideoLLaMA3-7B         "Time t.ts:" text from the timestamps the processor's load_video returns
          keye15      Keye-VL-1.5-8B         "<|frame|>t.t" text from the timestamps keye_vl_utils hands the processor
          minicpm45   MiniCPM-V-4.5          temporal_ids (0.1 s units) built by the README's encode_video helper
          internvl35  InternVL3.5-8B-HF      no clock: "FrameN:" order only
          llava_ov    LLaVA-OneVision-7B     no clock: frame order only
          llava_nv    LLaVA-NeXT-Video-7B    no clock: frame order only (4k context)
--cond    correct     2 fps with the metadata / timestamps the official recipe passes
          nometa      the same frames, but the call a user makes without fps / metadata / timestamps
          framecap    the official default frame cap or default sampling (long videos hit it)
          fps105      1.05 fps with correct metadata (non-integer frame interval: catches int() truncation)
          For the no-clock families the "metadata" is LLaVA-Video's official time instruction in the prompt
          (vtg_gen_rb.LLAVA_TIME); nometa = the official recipe as published (no time text at all).
--cpu-check  load only the processor/tokenizer, run preprocessing for --n items and write what would reach the model
             (frame indices, true frame times, the time text / temporal ids, token counts, library warnings) to --out.
Per row we keep 'true_ts' (seconds of the frames shown) and 'model_ts' (the times the model is told, parsed back out of
the expanded prompt, or temporal_ids*0.1); <out>.probe.txt (JSON; not *.json so score_cells.py skips it) holds the expanded prompt of the first item.
Throughput (2026-11-25, outputs unchanged): every prefetch thread builds inputs with its own processor instance (a fast
tokenizer shared across threads is not thread-safe, and one shared processor serialised the CPU work); --shard k/K keeps
items[k::K] so that several processes can share one GPU (merge with code_e2/merge_shards.py).
"""
import argparse, json, logging, math, os, re, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('FORCE_QWENVL_VIDEO_READER', 'decord')
import vtg_gen_rb as RB  # noqa: E402  (frozen-protocol helpers: datasets, prompts, prompt text, ordering, duration)

_R = os.environ.get('VTG_ROOT', '.')
_CL = os.environ.get('VTG_CANARY_LONG_DIR', f'{_R}/datasets/canary_long')
RB.DATASETS['canary_long'] = ('timelens', _CL + '/canary.json', _CL + '/videos')  # make_canary_long.py: 320 s / 640 s
DATASETS = RB.DATASETS

FAMILIES = ('glm41v', 'vllama3', 'keye15', 'minicpm45', 'internvl35', 'llava_ov', 'llava_nv')
CONDS = ('correct', 'nometa', 'framecap', 'fps105')
NOCLOCK = ('internvl35', 'llava_ov', 'llava_nv')
# no-clock families: frame budget for correct/fps105 (context / memory), and the official default frame count (framecap)
NOCLOCK_MAX = {'internvl35': 64, 'llava_ov': 64, 'llava_nv': 24}     # 256 / 196 / 144 tokens per frame
NOCLOCK_OFFICIAL = {'internvl35': 8, 'llava_ov': 32, 'llava_nv': 8}  # InternVL README num_segments=8; LLaVA-OV 32 (paper);
                                                                     # LLaVA-NeXT-Video HF card 8 frames
DEFAULT_MNT = {'glm41v': 2048}  # thinking model: answer comes after <think>...</think>
VL3_SYSTEM = 'You are a helpful assistant.'  # VideoLLaMA3 README conversation
KEYE_NOTHINK = '/no_think'  # Keye-VL-1.5 README mode switch (auto-think otherwise)
MCPM_MAX_FRAMES, MCPM_MAX_PACKING, MCPM_TIME_SCALE = 180, 3, 0.1  # MiniCPM-V-4.5 README "Chat with Video"


# ---------------------------------------------------------------------------------------------------------------- utils
class _Grab(logging.Handler):
    """Collect library warnings (e.g. Glm4vProcessor's 'Defaulting to fps=24') so the probe can show them."""
    def __init__(self):
        super().__init__(logging.WARNING); self.msgs = []

    def emit(self, rec):
        m = rec.getMessage()
        if m not in self.msgs:
            self.msgs.append(m[:400])


GRAB = _Grab()
logging.getLogger('transformers').addHandler(GRAB)


def reader(path):
    import decord
    vr = decord.VideoReader(path, num_threads=1)
    return vr, len(vr), float(vr.get_avg_fps())


def idx_at_fps(total, vfps, fps):
    """Frames at `fps` from t=0 (frame shown at k/fps), the generic 2-fps rule used for the no-clock families."""
    n = max(1, int(math.floor(total / vfps * fps + 1e-6)))
    return [min(total - 1, int(math.floor(k / fps * vfps + 1e-6))) for k in range(n)]


def uniform_idx(total, n):
    """Segment midpoints (InternVL get_index / LLaVA uniform sampling convention)."""
    n = max(1, min(n, total)); seg = total / n
    return [min(total - 1, int(seg / 2 + seg * k)) for k in range(n)]


def cap_uniform(idx, kmax):
    if len(idx) <= kmax:
        return idx
    import numpy as np
    return [idx[i] for i in np.linspace(0, len(idx) - 1, kmax).round().astype(int)]


def collapse(tok, ids):
    """Decode ids with runs of one repeated token (visual placeholders) collapsed to [tok xN]; the text between runs is
    decoded in one piece so sentencepiece spacing survives."""
    out, seg, i, ids = [], [], 0, [int(x) for x in ids]
    while i < len(ids):
        j = i
        while j < len(ids) and ids[j] == ids[i]:
            j += 1
        if j - i > 3:
            if seg:
                out.append(tok.decode(seg, skip_special_tokens=False)); seg = []
            out.append(f'[{tok.convert_ids_to_tokens(ids[i])} x{j - i}]')
        else:
            seg.extend(ids[i:j])
        i = j
    if seg:
        out.append(tok.decode(seg, skip_special_tokens=False))
    return ''.join(out)


def r3(xs):
    return None if xs is None else [round(float(x), 3) for x in xs]


# ---------------------------------------------------------------------------------------------------- family adapters
# prepare() -> dict(call=..., true_ts, idx, nframes, fps_used, note); build() -> (inputs, model_ts, expanded_text)

def user_msgs(fam, it, args, P, vpart):
    text = RB.prompt_text(it, P)
    if fam == 'keye15':
        text += KEYE_NOTHINK
    return text, RB.with_system([{'role': 'user', 'content': RB.order_content(args.order, vpart, {'type': 'text', 'text': text})}], P)


def prep_glm(it, args, P, proc):
    from transformers.video_utils import VideoMetadata
    vr, total, vfps = reader(it['path'])
    md = VideoMetadata(total_num_frames=total, fps=vfps)
    md.duration = total / vfps
    fps = 1.05 if args.cond == 'fps105' else 2.0
    # the processor's own sampler (video_processing_glm4v.py sample_frames: fps, max_duration=300 s cap); framecap = the
    # same official default, which only bites beyond 300 s (canary_long)
    idx = [int(x) for x in proc.video_processor.sample_frames(md, fps=fps)]
    md.frames_indices = idx
    frames = vr.get_batch(idx).asnumpy()
    text, msgs = user_msgs('glm41v', it, args, P, {'type': 'video'})
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + P.get('assistant_prefix', '')
    return dict(chat=chat, frames=frames, md=md, idx=idx, true_ts=[i / vfps for i in idx], nframes=len(idx),
                fps_used=len(idx) / (total / vfps))


def build_glm(p, args, proc):
    kw = {'videos': [p['frames']], 'do_sample_frames': False, 'return_tensors': 'pt'}
    if args.cond != 'nometa':
        kw['video_metadata'] = [p['md']]
    inputs = proc(text=[p['chat']], **kw)
    txt = collapse(proc.tokenizer, inputs['input_ids'][0])
    return inputs, [float(x) for x in re.findall(r'<\|end_of_image\|>(\d+(?:\.\d+)?)', txt)], txt


def vl3_load(path, fps, max_frames):
    """processing_videollama3.py load_video (L350-L424) with decord instead of ffmpeg (no ffmpeg/ffprobe in this environment):
    ffmpeg fps filter -> frame shown at k/fps; timestamps = arange(0, dur + 1/fps, 1/fps)[:n]; > max_frames ->
    linspace(0, n-1, max_frames, dtype=int) over frames and timestamps alike."""
    import numpy as np
    vr, total, vfps = reader(path)
    dur = total / vfps
    idx = idx_at_fps(total, vfps, fps)
    ts = np.arange(0.0, dur + 1 / fps, 1 / fps)[:len(idx)]
    if max_frames is not None and len(idx) > max_frames:
        sel = np.linspace(0, len(idx) - 1, max_frames, dtype=int)
        idx = [idx[i] for i in sel]; ts = ts[sel]
    frames = vr.get_batch(idx).asnumpy().transpose(0, 3, 1, 2)  # load_video returns (3, H, W) frames
    return [f for f in frames], [float(t) for t in ts], idx, vfps, total


def prep_vl3(it, args, P, proc):
    fps, mf = {'correct': (2.0, None), 'nometa': (2.0, None), 'framecap': (proc.fps, proc.max_frames),
               'fps105': (1.05, None)}[args.cond]  # framecap = processor_config.json defaults fps=1, max_frames=128
    frames, ts, idx, vfps, total = vl3_load(it['path'], fps, mf)
    vpart = {'type': 'video', 'video': frames, 'num_frames': len(frames)}
    if args.cond != 'nometa':
        vpart['timestamps'] = ts
    text, msgs = user_msgs('vllama3', it, args, P, vpart)
    conv = [{'role': 'system', 'content': VL3_SYSTEM}] + msgs
    return dict(conv=conv, idx=idx, true_ts=[i / vfps for i in idx], nframes=len(idx), fps_used=len(idx) / (total / vfps))


def build_vl3(p, args, proc):
    inputs = proc(conversation=p['conv'], add_generation_prompt=True, return_tensors='pt')
    txt = collapse(proc.tokenizer, inputs['input_ids'][0])
    return inputs, [float(x) for x in re.findall(r'Time (\d+(?:\.\d+)?)s:', txt)], txt


def keye_idx(total, vfps, fps):
    """keye_vl_utils 1.5.2 _read_video_decord: nframes = min(int(total / vfps * fps), 2048), linspace(...).round()."""
    import numpy as np
    n = min(int(total / vfps * fps), 2048)
    return np.linspace(0, total - 1, n).round().astype(int).tolist()


def prep_keye(it, args, P, proc):
    from keye_vl_utils import process_vision_info
    from PIL import Image
    vr, total, vfps = reader(it['path'])
    if args.cond == 'nometa':
        # the user decodes the frames (same indices as 'correct') and hands keye_vl_utils a frame list without 'fps':
        # fetch_video then sets timestamps=None, so the processor writes no time text
        idx = keye_idx(total, vfps, 2.0)
        vpart = {'type': 'video', 'video': [Image.fromarray(f) for f in vr.get_batch(idx).asnumpy()]}
    else:
        vpart = {'type': 'video', 'video': it['path']}
        if args.cond == 'correct':
            vpart.update(fps=2.0, max_frames=100000)
        elif args.cond == 'fps105':
            vpart.update(fps=1.05, max_frames=100000)
        # framecap: no fps / max_frames, keye_vl_utils defaults decide (FPS=2.0, <=2048 frames; README's first example)
        idx = keye_idx(total, vfps, vpart.get('fps', 2.0))
    text, msgs = user_msgs('keye15', it, args, P, vpart)
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + P.get('assistant_prefix', '')
    out = process_vision_info(msgs)
    vids, mmkw = out[1], dict(out[2])
    nfr = int(vids[0].shape[0])
    return dict(chat=chat, vids=vids, mmkw=mmkw, idx=idx, true_ts=[i / vfps for i in idx], nframes=nfr,
                fps_used=nfr / (total / vfps))


def build_keye(p, args, proc):
    # README call: processor(text, videos, padding=True, **mm_processor_kwargs) with what keye_vl_utils returned
    inputs = proc(text=[p['chat']], videos=p['vids'], padding=True, return_tensors='pt', **p['mmkw'])
    txt = collapse(proc.tokenizer, inputs['input_ids'][0])
    return inputs, [float(x) for x in re.findall(r'<\|frame\|>(\d+(?:\.\d+)?)', txt)], txt


def keye_drop_kwargs_call(p, proc):
    """CPU check only: the path-based call with mm_processor_kwargs dropped (Qwen-README-style omission)."""
    try:
        inputs = proc(text=[p['chat']], videos=p['vids'], padding=True, return_tensors='pt')
        txt = collapse(proc.tokenizer, inputs['input_ids'][0])
        return {'ok': True, 'n_in_tokens': int(inputs['input_ids'].shape[1]),
                'model_ts': [float(x) for x in re.findall(r'<\|frame\|>(\d+(?:\.\d+)?)', txt)][:40], 'head': txt[:300]}
    except Exception as e:
        return {'ok': False, 'error': f'{type(e).__name__}: {str(e)[:300]}'}


def mcpm_encode(path, choose_fps, force_packing=None):
    """MiniCPM-V-4.5 README encode_video, verbatim logic (uniform_sample at gap centres, packing, 0.1 s temporal ids)."""
    import numpy as np
    from scipy.spatial import cKDTree
    vr, total, fps = reader(path)
    dur = total / fps
    if choose_fps * int(dur) <= MCPM_MAX_FRAMES:
        packing = 1
        choose = round(min(choose_fps, round(fps)) * min(MCPM_MAX_FRAMES, dur))
    else:
        packing = math.ceil(dur * choose_fps / MCPM_MAX_FRAMES)
        if packing <= MCPM_MAX_PACKING:
            choose = round(dur * choose_fps)
        else:
            choose, packing = round(MCPM_MAX_FRAMES * MCPM_MAX_PACKING), MCPM_MAX_PACKING
    gap = total / choose
    idx = np.array([int(i * gap + gap / 2) for i in range(choose)])
    if force_packing:
        packing = min(force_packing, MCPM_MAX_PACKING)
    frames = vr.get_batch(idx.tolist()).asnumpy()
    scale = np.arange(0, dur, MCPM_TIME_SCALE)
    _, near = cKDTree(scale[:, None]).query((idx / fps)[:, None])
    ts_id = (scale[near] / MCPM_TIME_SCALE).astype(np.int32)
    groups = [ts_id[i:i + packing].tolist() for i in range(0, len(ts_id), packing)]
    return frames, groups, idx.tolist(), fps, total, packing


def prep_mcpm(it, args, P, proc):
    from PIL import Image
    cf = {'correct': 2.0, 'nometa': 2.0, 'framecap': 5.0, 'fps105': 1.05}[args.cond]  # README calls encode_video(path, 5)
    frames, groups, idx, vfps, total, packing = mcpm_encode(it['path'], cf)
    imgs = [Image.fromarray(f.astype('uint8')).convert('RGB') for f in frames]
    text = RB.prompt_text(it, P)
    # model.chat(): every PIL image becomes "(<image>./</image>)", joined by "\n" with the text, in content order
    parts = ['(<image>./</image>)'] * len(imgs)
    content = '\n'.join(parts + [text] if args.order != 'text_first' else [text] + parts)
    msgs = [{'role': 'user', 'content': content}]
    if P.get('system'):
        msgs = [{'role': 'system', 'content': P['system']}] + msgs
    chat = proc.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return dict(chat=chat + P.get('assistant_prefix', ''), imgs=imgs, groups=groups if args.cond != 'nometa' else None,
                idx=idx, true_ts=[i / vfps for i in idx], nframes=len(idx), fps_used=len(idx) / (total / vfps),
                packing=packing if args.cond != 'nometa' else 1)


def build_mcpm(p, args, proc):
    # model.chat(..., use_image_id=False, max_slice_nums=1, temporal_ids=...) as in the README video example;
    # max_length raised from chat()'s 16384 so that no condition is truncated (nometa has no packing: 64 tokens/frame)
    inputs = proc([p['chat']], [p['imgs']], max_slice_nums=1, use_image_id=False, temporal_ids=p['groups'],
                  return_tensors='pt', max_length=65536)
    txt = collapse(proc.tokenizer, inputs['input_ids'][0])
    mts = None if p['groups'] is None else [t * MCPM_TIME_SCALE for g in p['groups'] for t in g]
    return inputs, mts, txt


def prep_noclock(fam, it, args, P, proc):
    vr, total, vfps = reader(it['path'])
    if args.cond == 'framecap':
        idx = uniform_idx(total, NOCLOCK_OFFICIAL[fam])
    else:
        idx = cap_uniform(idx_at_fps(total, vfps, 1.05 if args.cond == 'fps105' else 2.0), NOCLOCK_MAX[fam])
    frames = vr.get_batch(idx).asnumpy()
    times = [i / vfps for i in idx]
    text = RB.prompt_text(it, P)
    if args.cond != 'nometa':  # LLaVA-Video's official time instruction carries the clock
        text = RB.LLAVA_TIME.format(dur=total / vfps, n=len(idx), times=','.join(f'{t:.2f}s' for t in times)) + '\n' + text
    msgs = RB.with_system([{'role': 'user', 'content': RB.order_content(args.order, {'type': 'video'}, {'type': 'text', 'text': text})}], P)
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + P.get('assistant_prefix', '')
    return dict(chat=chat, frames=frames, idx=idx, true_ts=times, nframes=len(idx), fps_used=len(idx) / (total / vfps))


# InternVL3.5-8B-HF ships a video_preprocessor_config.json with the class defaults (384 px, CLIP mean/std), which
# gives 27x27 patches that the 0.5 pixel shuffle cannot split. The model and its image processor use 448 px and
# ImageNet mean/std (also the original InternVL load_video), so video frames get the same settings.
VIDEO_OVERRIDE = {'internvl35': dict(size={'height': 448, 'width': 448}, image_mean=[0.485, 0.456, 0.406],
                                     image_std=[0.229, 0.224, 0.225])}


def build_noclock(p, args, proc):
    # a fresh copy per call: the processor pops keys out of videos_kwargs, so a shared dict reverts to 384 px after
    # the first item
    import copy
    kw = copy.deepcopy(VIDEO_OVERRIDE.get(args.family, {}))
    inputs = proc(text=[p['chat']], videos=[p['frames']], return_tensors='pt', do_sample_frames=False,
                  videos_kwargs=kw) if kw else proc(text=[p['chat']], videos=[p['frames']], return_tensors='pt',
                                                     do_sample_frames=False)
    txt = collapse(proc.tokenizer, inputs['input_ids'][0])
    m = re.search(r'These frames are located at (.*?)\.Please', txt)
    return inputs, ([float(x) for x in re.findall(r'(\d+(?:\.\d+)?)s', m.group(1))] if m else None), txt


def prepare(fam, it, args, P, proc):
    if fam == 'glm41v':
        return prep_glm(it, args, P, proc)
    if fam == 'vllama3':
        return prep_vl3(it, args, P, proc)
    if fam == 'keye15':
        return prep_keye(it, args, P, proc)
    if fam == 'minicpm45':
        return prep_mcpm(it, args, P, proc)
    return prep_noclock(fam, it, args, P, proc)


def build(fam, p, args, proc):
    fn = {'glm41v': build_glm, 'vllama3': build_vl3, 'keye15': build_keye, 'minicpm45': build_mcpm}.get(fam, build_noclock)
    return fn(p, args, proc)


def glm_default_call(p, proc):
    """CPU check only: the same pre-sampled frames without metadata and WITHOUT do_sample_frames=False."""
    try:
        inputs = proc(text=[p['chat']], videos=[p['frames']], return_tensors='pt')
        txt = collapse(proc.tokenizer, inputs['input_ids'][0])
        return {'ok': True, 'model_ts': [float(x) for x in re.findall(r'<\|end_of_image\|>(\d+(?:\.\d+)?)', txt)][:40]}
    except Exception as e:
        return {'ok': False, 'error': f'{type(e).__name__}: {str(e)[:300]}'}


# --------------------------------------------------------------------------------------------------------- loading
def vl3_compat():
    """VideoLLaMA3's remote image_processing file imports VideoInput from transformers.image_utils, where it lived up to
    4.51.3; from 4.52 it is in transformers.video_utils (a type alias, only used in annotations). Keye-VL-1.5 needs >= 4.52,
    so the shared evaluation venv (4.55.4) restores the old import location instead of keeping a second venv."""
    import transformers.image_utils as iu
    if not hasattr(iu, 'VideoInput'):
        from transformers.video_utils import VideoInput
        iu.VideoInput = VideoInput


def load_processor(fam, path):
    from transformers import AutoProcessor
    if fam == 'vllama3':
        vl3_compat()
    if fam in ('vllama3', 'keye15', 'minicpm45'):
        return AutoProcessor.from_pretrained(path, trust_remote_code=True)
    return AutoProcessor.from_pretrained(path)


_TL = threading.local()
_LOAD_LOCK = threading.Lock()  # processor construction (remote-code import) one thread at a time; the use is lock-free


def thread_processor(fam, path):
    """The calling thread's own processor, loaded from the same directory with the same arguments as the main one.
    Prefetch threads used to share one processor: its fast tokenizer is not thread-safe (padding/truncation state is
    set per call) and the shared object serialised the CPU work. Same files and arguments -> same inputs
    (tools/e2tl7_equiv_check.py compares them tensor by tensor against the single-thread path)."""
    p = getattr(_TL, 'proc', None)
    if p is None:
        with _LOAD_LOCK:
            p = _TL.proc = load_processor(fam, path)
    return p


def make_work(fam, args, P):
    """-> work(item) -> (prepared, inputs, model_ts, expanded_text, dur), run in the prefetch threads."""
    def work(it):
        proc = thread_processor(fam, args.model)
        p = prepare(fam, it, args, P, proc)
        inputs, model_ts, txt = build(fam, p, args, proc)
        return p, inputs, model_ts, txt, it.get('dur') or RB.video_duration(it['path'])
    return work


def load_model(fam, path):
    import torch
    import transformers
    tf_major = int(transformers.__version__.split('.')[0])
    dkw = {'dtype': torch.bfloat16} if tf_major >= 5 else {'torch_dtype': torch.bfloat16}
    dm = {'device_map': {'': 0}}
    if fam == 'glm41v':
        from transformers import Glm4vForConditionalGeneration as C
        m = C.from_pretrained(path, **dm, **dkw)
    elif fam == 'vllama3':
        vl3_compat()
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, attn_implementation='flash_attention_2', **dm, **dkw)
    elif fam == 'keye15':
        from transformers import AutoModel
        m = AutoModel.from_pretrained(path, trust_remote_code=True, attn_implementation='flash_attention_2', **dm, **dkw)
    elif fam == 'minicpm45':
        from transformers import AutoModel
        m = AutoModel.from_pretrained(path, trust_remote_code=True, attn_implementation='sdpa', **dm, **dkw)
    elif fam == 'internvl35':
        from transformers import AutoModelForImageTextToText as C
        m = C.from_pretrained(path, **dm, **dkw)
    elif fam == 'llava_ov':
        from transformers import LlavaOnevisionForConditionalGeneration as C
        m = C.from_pretrained(path, **dm, **dkw)
    else:
        from transformers import LlavaNextVideoForConditionalGeneration as C
        m = C.from_pretrained(path, **dm, **dkw)
    return m.eval()


def generate(fam, model, proc, inputs, mnt):
    import torch
    with torch.no_grad():
        if fam == 'minicpm45':
            tok = proc.tokenizer
            inputs = inputs.to(model.device)
            inputs.pop('image_sizes', None)
            res = model.generate(**inputs, tokenizer=tok, max_new_tokens=mnt, decode_text=True, do_sample=False, num_beams=1)
            return res[0], int(inputs['input_ids'].shape[1]), len(tok.encode(res[0], add_special_tokens=False))
        if fam == 'vllama3':
            inputs = {k: (v.to(model.device) if hasattr(v, 'to') else v) for k, v in inputs.items()}
            if 'pixel_values' in inputs:
                inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16)
        else:
            inputs = inputs.to(model.device)
            for k in ('pixel_values', 'pixel_values_videos'):
                if k in inputs and inputs[k].is_floating_point():
                    inputs[k] = inputs[k].to(torch.bfloat16)
        out = model.generate(**inputs, max_new_tokens=mnt, do_sample=False, use_cache=True)
        n_in = int(inputs['input_ids'].shape[1])
        # VideoLLaMA3's remote generate() calls super().generate(inputs_embeds=...) without input_ids, and HF then
        # returns only the new tokens; slicing off n_in positions emptied every answer (fixed 2026-11-27).
        gen = out[0] if fam == 'vllama3' else out[0, n_in:]
        return clean_decode(proc, gen), n_in, int(gen.shape[0])


def clean_decode(proc, gen):
    """Keep <think>/<answer> tags (special tokens in some tokenizers, e.g. GLM-4.1V) so the frozen parser can find the
    answer region; drop only control tokens of the <|...|> / <s> kind."""
    raw = proc.decode(gen, skip_special_tokens=False)
    raw = re.sub(r'<\|[^<>|]{1,40}\|>', '', raw)
    return raw.replace('</s>', '').replace('<s>', '').strip()


# ------------------------------------------------------------------------------------------------------------ main
def build_ap():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--family', required=True, choices=FAMILIES)
    ap.add_argument('--cond', required=True, choices=CONDS)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', choices=sorted(DATASETS), default='canary')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--qids', type=int, nargs='*', default=None, help='only these qids (applied after --offset/--n)')
    ap.add_argument('--prompt', default='timer1_default')
    ap.add_argument('--order', choices=['video_first', 'text_first'], default='video_first')
    ap.add_argument('--max-new-tokens', type=int, default=None)
    ap.add_argument('--prefetch', type=int, default=3, help='CPU threads preprocessing upcoming items while the GPU generates')
    ap.add_argument('--shard', default=None, help="k/K: keep items[k::K] (after --offset/--n/--qids); one process per shard")
    ap.add_argument('--cpu-check', action='store_true', help='processor only: write what would reach the model, no generation')
    return ap


def main():
    args = build_ap().parse_args()
    prompts, prompts_rb = RB.load_prompts()
    if args.prompt not in prompts:
        raise SystemExit(f'[e2] unknown prompt {args.prompt!r}')
    P = prompts[args.prompt]
    fam = args.family
    mnt = args.max_new_tokens or DEFAULT_MNT.get(fam) or int(P['mnt'])
    items = RB.load_items(args.dataset)[args.offset:(args.offset + args.n) if args.n else None]
    if args.qids:
        items = [it for it in items if int(it['qid']) in set(args.qids)]
    if args.shard:
        k, K = (int(x) for x in args.shard.split('/'))
        items = items[k::K]
    import torch
    import transformers
    lib = {'torch': torch.__version__, 'transformers': transformers.__version__}
    proc = load_processor(fam, args.model)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f'[e2] {fam} cond={args.cond} {args.dataset} n={len(items)} prompt={args.prompt} order={args.order} '
          f'mnt={mnt} cpu_check={args.cpu_check} lib={lib}', flush=True)

    def probe_of(it, p, inputs, model_ts, txt):
        pr = {'qid': it['qid'], 'video': it['video'], 'cond': args.cond, 'family': fam, 'nframes': p['nframes'],
              'fps_used': round(p['fps_used'], 4), 'frame_idx': p.get('idx'), 'true_ts': r3(p.get('true_ts')),
              'model_ts': r3(model_ts), 'n_in_tokens': int(inputs['input_ids'].shape[1]),
              'grids': {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in inputs.items()
                        if k in ('video_grid_thw', 'second_per_grid_ts', 'num_frames')},
              'warnings': list(GRAB.msgs)}
        if fam == 'minicpm45':
            pr['temporal_ids'] = p['groups']; pr['packing'] = p['packing']
        if fam == 'keye15':
            pr['mm_processor_kwargs'] = {k: [(x.tolist() if hasattr(x, 'tolist') else x) for x in v] for k, v in p['mmkw'].items()}
        pr['expanded_prompt'] = txt
        return pr

    if args.cpu_check:
        probes = []
        for it in items:
            GRAB.msgs.clear()
            p = prepare(fam, it, args, P, proc)
            inputs, model_ts, txt = build(fam, p, args, proc)
            pr = probe_of(it, p, inputs, model_ts, txt)
            if fam == 'glm41v' and args.cond == 'nometa':
                pr['default_call_without_do_sample_frames_false'] = glm_default_call(p, proc)
            if fam == 'keye15' and args.cond == 'correct':
                pr['alt_call_dropping_mm_processor_kwargs'] = keye_drop_kwargs_call(p, proc)
            probes.append(pr)
            print(f"[cpu] qid={it['qid']} dur={it.get('dur')} nframes={p['nframes']} fps_used={p['fps_used']:.3f} "
                  f"n_in={pr['n_in_tokens']}\n  true_ts[:12]={pr['true_ts'][:12] if pr['true_ts'] else None} "
                  f"last={pr['true_ts'][-1] if pr['true_ts'] else None}\n  model_ts[:12]={pr['model_ts'][:12] if pr['model_ts'] else None} "
                  f"last={pr['model_ts'][-1] if pr['model_ts'] else None}\n  warnings={pr['warnings']}", flush=True)
        json.dump({'args': vars(args), 'lib': lib, 'probes': probes}, open(args.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        print(f'[cpu] wrote {args.out}', flush=True)
        return

    part = args.out + '.partial.jsonl'
    done = {}
    if os.path.exists(part):
        for line in open(part, encoding='utf-8'):
            try:
                r = json.loads(line); done[int(r['qid'])] = r
            except Exception:
                pass
    todo = [it for it in items if int(it['qid']) not in done]
    model = load_model(fam, args.model)
    pf = open(part, 'a', encoding='utf-8')
    t0 = time.time()

    work = make_work(fam, args, P)
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, args.prefetch)) as ex:
        q = deque(); seq = iter(todo); j = 0
        while True:
            while len(q) < 2 * args.prefetch:
                nxt = next(seq, None)
                if nxt is None:
                    break
                q.append((nxt, ex.submit(work, nxt)))
            if not q:
                break
            it, fut = q.popleft()
            p, inputs, model_ts, txt, dur = fut.result()
            if j == 0 and not (done and os.path.exists(args.out + '.probe.txt')):  # a resumed run keeps its first item's probe
                pr = probe_of(it, p, inputs, model_ts, txt)
                json.dump(pr, open(args.out + '.probe.txt', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
                print('[e2] first item: nframes', p['nframes'], 'model_ts[:8]', r3(model_ts[:8]) if model_ts else None,
                      'warnings', GRAB.msgs, flush=True)
            raw, n_in, n_out = generate(fam, model, proc, inputs, mnt)
            r = {'qid': it['qid'], 'video': it['video'], 'query': it['query'], 'gs': it['gs'], 'ge': it['ge'],
                 'dur': dur, 'raw': raw, 'nframes': p['nframes'],
                 'fps_used': p['fps_used'], 'n_in_tokens': n_in, 'n_out_tokens': n_out,
                 'true_ts': r3(p.get('true_ts')), 'model_ts': r3(model_ts), 'cond': args.cond, 'family': fam}
            done[int(it['qid'])] = r
            pf.write(json.dumps(r, ensure_ascii=False) + '\n'); pf.flush()
            j += 1
            if j % 25 == 0:
                print(f'  [e2] {j}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
    pf.close()
    rows = [done[int(it['qid'])] for it in items]
    json.dump(rows, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False)
    gcfg = None
    try:
        gcfg = json.load(open(os.path.join(args.model, 'generation_config.json')))
    except Exception:
        pass
    meta = {'instrument': 'vtg_gen_e2.py', 'instrument_sha16': RB.sha16_file(os.path.abspath(__file__)),
            'rb_sha16': RB.sha16_file(os.path.abspath(RB.__file__)),
            'prompts_sha16': RB.sha16_file(os.path.join(RB.HERE, 'prompts.json')),
            'prompts_rebuttal_sha16': RB.sha16_file(prompts_rb) if prompts_rb else None, 'prompt_text': P['text'],
            'system_prompt': P.get('system'), 'family': fam, 'cond': args.cond, 'args': vars(args), 'max_new_tokens': mnt,
            'decoding': 'greedy (do_sample=False, num_beams=1)', 'checkpoint_generation_config': gcfg, 'lib': lib,
            'warnings': list(GRAB.msgs), 'dataset_ann_sha16': RB.sha16_file(DATASETS[args.dataset][1]), 'n_rows': len(rows),
            'elapsed_s': round(time.time() - t0, 1), 
            'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    json.dump(meta, open(args.out + '.meta.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'[e2] DONE n={len(rows)} elapsed={time.time()-t0:.0f}s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
