#!/usr/bin/env python3
"""vllm_rope_log.py --model M --out OUT.json [--gpu-mem 0.36] [--qid 0]
Runtime log of the M-RoPE positions vLLM actually uses for Qwen2.5-VL (code_dev_confounds, review-fix round 2).
No installed file is edited: before LLM() is built, the in-process GPU model runner is monkey-patched
(VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps engine core and worker in this process) so that
  (1) _init_mrope_positions(req_state) records req_state.mrope_positions after vLLM computed them, and
  (2) _calc_mrope_positions(scheduler_output) records the temporal row of the runner's mrope_positions buffer for the
      first scheduled (prefill) step, i.e. the positions copied to the GPU for the forward pass;
  (3) the function that consumes second_per_grid_ts (model.get_mrope_input_positions in 0.30,
      MRotaryEmbedding.get_input_positions_tensor / model.get_mrope_input_positions in 0.11) records the spg it receives.
Inputs are built by vtg_gen.prepare() exactly as the evaluator builds them (same video, frames, processor kwargs);
settings x metadata modes are run one request at a time. Writes OUT (json list) and OUT.meta.json."""
import argparse, json, os, sys, time, types
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vtg_gen as G

SETTINGS = {  # name: (prompt, fps, max_frames, total_pixels, min_pixels) -- same as mech rope_probe / Table 3 cells
    'fps2': ('timer1_default', 2.0, 768, 3584 * 28 * 28, 16 * 28 * 28),
    'lmms32': ('lmms_eval', 2.0, 32, 19267584, 200704),
}
LOG = {'init': [], 'buf': [], 'spg_calls': [], 'ret': [], 'fwd': [], 'armed': False}


def to_list(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
    except Exception:
        pass
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return x.tolist()
    except Exception:
        pass
    return x


def jdefault(o):
    v = to_list(o)
    if v is o:
        try:
            return [to_list(x) for x in o]
        except Exception:
            return repr(o)
    return v


def find_spg(obj, depth=0):
    """Search mm_features / mm_kwargs structures for second_per_grid_ts (layout differs across vLLM versions)."""
    if depth > 5 or obj is None:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'second_per_grid_ts':
                v = getattr(v, 'data', v)
                return to_list(v)
            r = find_spg(v, depth + 1)
            if r is not None:
                return r
        return None
    if isinstance(obj, (list, tuple)):
        for v in obj:
            r = find_spg(v, depth + 1)
            if r is not None:
                return r
        return None
    for attr in ('data', 'mm_kwargs', 'mm_features', '__dict__'):
        if hasattr(obj, attr):
            r = find_spg(getattr(obj, attr), depth + 1)
            if r is not None:
                return r
    return None


def install_patches():
    import vllm.v1.worker.gpu_model_runner as gmr
    R = gmr.GPUModelRunner
    o_init, o_calc = R._init_mrope_positions, R._calc_mrope_positions

    def init(self, req_state):
        out = o_init(self, req_state)
        LOG['init'].append({'req_id': str(getattr(req_state, 'req_id', '?')), 'positions': to_list(req_state.mrope_positions),
                            'delta': to_list(getattr(req_state, 'mrope_position_delta', None)),
                            'prompt_token_ids': list(req_state.prompt_token_ids or []),
                            'spg_in_req_state': find_spg(getattr(req_state, 'mm_features', None) or getattr(req_state, 'mm_kwargs', None))})
        return out

    def calc(self, scheduler_output):
        out = o_calc(self, scheduler_output)
        n = int(getattr(scheduler_output, 'total_num_scheduled_tokens', 0) or 0)
        if n > 1:
            LOG['buf'].append({'n': n, 'temporal': to_list(self.mrope_positions.cpu[0, :n])})
        return out
    R._init_mrope_positions, R._calc_mrope_positions = init, calc
    patched = ['GPUModelRunner._init_mrope_positions', 'GPUModelRunner._calc_mrope_positions']
    # spg consumers
    try:
        from vllm.model_executor.models import qwen2_5_vl as Q
        C = Q.Qwen2_5_VLForConditionalGeneration
        if 'get_mrope_input_positions' in C.__dict__:
            raw = C.__dict__['get_mrope_input_positions']
            is_cm = isinstance(raw, classmethod)
            f = raw.__func__ if is_cm else raw

            def gmip(self_or_cls, *a, **kw):
                spg = kw.get('second_per_grid_ts')
                if spg is None:
                    spg = find_spg(kw.get('mm_features') or (a[1] if len(a) > 1 else None))
                out = f(self_or_cls, *a, **kw)
                pos = out[0] if isinstance(out, tuple) else out
                toks = kw.get('input_tokens', a[0] if a else None)
                LOG['spg_calls'].append({'fn': 'Qwen2_5_VLForConditionalGeneration.get_mrope_input_positions', 'spg': to_list(spg)})
                LOG['ret'].append({'positions_t': to_list(pos[0]) if pos is not None else None,
                                   'input_tokens': list(to_list(toks)) if toks is not None else None})
                return out
            setattr(C, 'get_mrope_input_positions', classmethod(gmip) if is_cm else gmip)
            patched.append('Qwen2_5_VLForConditionalGeneration.get_mrope_input_positions (+return)')
        # positions that reach the model's forward() on the prefill step (piecewise/eager path runs Python forward)
        f_fwd = C.forward

        def fwd(self, input_ids=None, positions=None, *a, **kw):
            try:
                if positions is not None and positions.dim() == 2 and positions.shape[-1] > 1 and LOG['armed']:
                    LOG['fwd'].append(positions[0].detach().cpu().tolist())
            except Exception as e:
                LOG['fwd'].append(f'err {e!r}')
            return f_fwd(self, input_ids, positions, *a, **kw)
        C.forward = fwd
        patched.append('Qwen2_5_VLForConditionalGeneration.forward (positions on prefill)')
    except Exception as e:
        patched.append(f'qwen2_5_vl patch failed: {e!r}')
    try:
        from vllm.model_executor.layers.rotary_embedding import mrope as MR
        M = MR.MRotaryEmbedding
        for name in ('get_input_positions_tensor', '_vl_get_input_positions_tensor'):
            if name in M.__dict__:
                raw = M.__dict__[name]
                f = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else raw

                def w(cls, *a, _f=f, _n=name, **kw):
                    LOG['spg_calls'].append({'fn': f'MRotaryEmbedding.{_n}', 'spg': to_list(kw.get('second_per_grid_ts'))})
                    out = _f(cls, *a, **kw)
                    pos = out[0] if isinstance(out, tuple) else out
                    toks = kw.get('input_tokens', a[0] if a else None)
                    LOG['ret'].append({'fn': _n, 'positions_t': to_list(pos[0]) if pos is not None else None,
                                       'input_tokens': list(to_list(toks)) if toks is not None else None})
                    return out
                setattr(M, name, classmethod(w))
                patched.append(f'MRotaryEmbedding.{name}')
    except Exception as e:
        patched.append(f'mrope patch skipped: {e!r}')
    return patched


def summarize(pos_t, ids, vid_tok, grid_t):
    mask = [i for i, t in enumerate(ids) if t == vid_tok]
    tv = [pos_t[i] for i in mask]
    if not tv:
        return {'n_video_tokens': 0}
    g = len(tv) // grid_t if grid_t else None
    groups = [tv[i * g] - tv[0] for i in range(grid_t)] if g else None
    ok = all(len(set(tv[i * g:(i + 1) * g])) == 1 for i in range(grid_t)) if g else None
    steps = [b - a for a, b in zip(groups, groups[1:])] if groups else None
    return {'n_video_tokens': len(tv), 'n_unique_temporal': len(set(tv)), 'constant_within_group': ok,
            'temporal_rel_groups': groups, 'steps': sorted(set(steps)) if steps else None,
            'temporal_rel_last': groups[-1] if groups else None, 'first_abs': tv[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--gpu-mem', type=float, default=0.36); ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--qid', type=int, default=0); ap.add_argument('--settings', default='fps2,lmms32')
    ap.add_argument('--metas', default='omit,pass')
    ap.add_argument('--video-pruning-rate', type=float, default=None, help='optional EVS pruning path (off in every evaluation cell)')
    a = ap.parse_args()
    import torch, transformers, vllm
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    patched = install_patches()
    print('[rope] patched', patched, flush=True)
    proc = AutoProcessor.from_pretrained(a.model)
    prompts = json.load(open(os.path.join(HERE, 'prompts.json'), encoding='utf-8'))
    it = G.load_items('charades_sta')[a.qid]
    extra = {} if a.video_pruning_rate is None else {'video_pruning_rate': a.video_pruning_rate}
    llm = LLM(model=a.model, limit_mm_per_prompt={'video': 1, 'image': 0}, gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, seed=0, enable_prefix_caching=False, **extra)
    hf_cfg = json.load(open(os.path.join(a.model, 'config.json')))
    vid_tok = hf_cfg.get('video_token_id', 151656)
    tps = hf_cfg.get('vision_config', {}).get('tokens_per_second')
    sp = SamplingParams(temperature=0.0, max_tokens=8)
    recs = []
    for s in a.settings.split(','):
        pname, fps, mf, tp, mp = SETTINGS[s]
        for meta_mode in a.metas.split(','):
            ns = types.SimpleNamespace(fps=fps, max_frames=mf, total_pixels=tp, min_pixels=mp, order='video_first', video_meta=meta_mode)
            chat, vid, meta, vkw, nfr, fps_used = G.prepare(it, ns, prompts[pname], proc, 'qwen25')
            if meta_mode == 'pass':
                mm = {'video': [(vid, meta)]}; kw = dict(vkw); kw['do_sample_frames'] = False
            else:
                mm = {'video': [vid]}; kw = dict(vkw)
            for k in LOG:
                if isinstance(LOG[k], list):
                    LOG[k].clear()
            LOG['armed'] = True
            o = llm.generate([{'prompt': chat, 'multi_modal_data': mm, 'mm_processor_kwargs': kw}], sp, use_tqdm=False)[0]
            LOG['armed'] = False
            grid_t = (nfr + 1) // 2
            rec = {'vllm': vllm.__version__, 'transformers': transformers.__version__, 'torch': torch.__version__,
                   'setting': s, 'video_meta': meta_mode, 'video': it['video'], 'qid': it['qid'], 'nframes': nfr,
                   'fps_used': round(fps_used, 5), 'mm_processor_kwargs': {k: v for k, v in kw.items()},
                   'true_spg': round(2 / fps_used, 5), 'grid_t': grid_t, 'tokens_per_second': tps,
                   'n_prompt_tokens': len(o.prompt_token_ids), 'answer': o.outputs[0].text,
                   'spg_calls': LOG['spg_calls'][:4]}
            if LOG['init']:
                ini = LOG['init'][-1]
                rec['spg_in_req_state'] = ini['spg_in_req_state']; rec['mrope_position_delta'] = ini['delta']
                rec['req_state'] = summarize(ini['positions'][0], ini['prompt_token_ids'], vid_tok, grid_t)
                if LOG['buf']:
                    b = LOG['buf'][0]
                    ids = ini['prompt_token_ids'][:b['n']]
                    rec['runner_buffer_first_step'] = dict(summarize(b['temporal'], ids, vid_tok, grid_t), n_scheduled=b['n'],
                                                         equals_req_state=b['temporal'] == ini['positions'][0][:b['n']])
                    # last prefill buffer (after any pruning recompute): unique temporal ids at video tokens, rel. to first
                    bl = LOG['buf'][-1]
                    vt = [t for t, tok in zip(bl['temporal'], ini['prompt_token_ids'][:bl['n']]) if tok == vid_tok]
                    rec['runner_buffer_last_prefill'] = {'n_buffers': len(LOG['buf']), 'n_scheduled': bl['n'], 'n_video_tokens': len(vt),
                                                         'unique_temporal_rel': sorted({t - vt[0] for t in vt}) if vt else None}
            ptoks = list(o.prompt_token_ids)
            if LOG['ret']:  # return value of the spg consumer (positions vLLM computed for this prompt)
                r = LOG['ret'][-1]
                toks = r['input_tokens'] if r.get('input_tokens') and len(r['input_tokens']) == len(r['positions_t'] or []) else ptoks
                rec['computed_positions'] = dict(summarize(r['positions_t'], toks, vid_tok, grid_t), n=len(r['positions_t'] or []),
                                                 n_calls=len(LOG['ret']))
            fw = [x for x in LOG['fwd'] if isinstance(x, list)]
            if fw:  # positions argument of the first prefill forward() (single request, prefix caching off)
                p = fw[0]
                rec['forward_positions_prefill'] = dict(summarize(p[:len(ptoks)], ptoks[:len(p)], vid_tok, grid_t), n=len(p),
                                                        n_prefill_calls=len(fw),
                                                        equals_computed=(LOG['ret'] and p[:len(ptoks)] == LOG['ret'][-1]['positions_t'][:len(p)]))
            rec['fwd_errors'] = [x for x in LOG['fwd'] if not isinstance(x, list)][:2]
            exp = [int(i * (2 / fps_used) * tps) for i in range(grid_t)] if tps else None
            rec['expected_float_true_spg_groups'] = exp[:16] if exp else None
            recs.append(rec)
            print('[rope]', json.dumps(rec, default=jdefault)[:1500], flush=True)
    json.dump(recs, open(a.out, 'w'), indent=1, default=jdefault)
    json.dump({'instrument': 'vllm_rope_log.py', 'instrument_sha16': G.sha16_file(os.path.abspath(__file__)),
               'vtg_gen_sha16': G.sha16_file(os.path.join(HERE, 'vtg_gen.py')), 'patched': patched, 'args': vars(a),
               'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(a.out + '.meta.json', 'w'), indent=1)
    print('[rope] DONE', a.out, flush=True)


if __name__ == '__main__':
    main()
