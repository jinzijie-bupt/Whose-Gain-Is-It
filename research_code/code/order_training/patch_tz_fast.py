#!/usr/bin/env python3
"""patch_tz_fast.py - O3 GRPO speed-up: asserted edits to a copy of TimeZero_o3 (TimeZero d1a0d54 + patch_tz.py).

Touches only src/open_r1/trainer/grpo_trainer_video.py. Every switch is read from the environment at import time and
defaults to off; with all switches off the patched trainer computes exactly what TimeZero_o3 computes.

  O3_FAST=1         Skip redundant work, same algorithm. (a) The 8 sequences of a GRPO group carry 8 identical copies of
                    one video; the vision tower mixes nothing across videos (window and full attention are restricted
                    to one frame group by cu_seqlens), so it is run on one copy and its output repeated 8 times. The
                    forward values are the same and the backward is the same sum of the 8 copies' gradients.
                    (b) lm_head logits are computed only at the positions that are used: the completion log-probs need
                    the last C+1 positions, generation needs the last one; the original computes all ~3.4k prompt
                    positions (7.6 GiB of bf16 logits per 8-sequence micro-batch; the generation pre-fill of these
                    logits is the allocation that ran out of memory under plain ZeRO-3 at step 2).
  O3_FAST_PREFIX=1  (only with O3_FAST=1) Generation pre-fills the prompt, identical for the 8 samples, once (batch 1)
                    and repeats its KV cache 8 times instead of pre-filling 8 copies. Sampling (temperature, top-k/p,
                    EOS handling, RNG draws) is unchanged: generate() samples the same (8, V) next-token distributions.
  O3_PROFILE=1      One line per rank and micro-step: CUDA-synchronised wall time of each phase and peak GPU memory.
  O3_FAST_CHECK=1   (only with O3_FAST=1) First micro-step only: reference-model completion log-probs with and without
                    O3_FAST, and (with O3_FAST_PREFIX) first-token logits with and without the shared pre-fill; prints
                    the max and mean absolute differences. Costs one extra reference forward and pre-fill, once.

usage: python patch_tz_fast.py <copy of TimeZero_o3>
"""
import os
import sys

FAST_HELPER = r'''
# ---- O3 speed-up (code_o3/patch_tz_fast.py); all switches default to off, see that file for what each one does ----
import copy as _o3f_copy, time as _o3f_time
from contextlib import contextmanager as _o3f_contextmanager
from transformers.cache_utils import DynamicCache as _O3fDynamicCache
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as _o3f_mq

O3F_FAST = _o3_os.environ.get("O3_FAST", "0") == "1"
O3F_PREFIX = O3F_FAST and _o3_os.environ.get("O3_FAST_PREFIX", "0") == "1"
O3F_PROFILE = _o3_os.environ.get("O3_PROFILE", "0") == "1"
O3F_CHECK = O3F_FAST and _o3_os.environ.get("O3_FAST_CHECK", "0") == "1"
_O3F = {"dedup": False, "keep": None, "dedup_calls": 0}
_o3f_vision_forward = _o3f_mq.Qwen2_5_VisionTransformerPretrainedModel.forward


def _o3f_vision_forward_dedup(self, hidden_states, grid_thw):
    """n identical videos (same grid, same pixels): run the tower on one and repeat its output n times."""
    n = grid_thw.shape[0]
    if _O3F["dedup"] and n > 1 and hidden_states.shape[0] % n == 0 and bool((grid_thw == grid_thw[:1]).all()):
        p = hidden_states.shape[0] // n
        one = hidden_states[:p]
        if torch.equal(hidden_states.reshape(n, p, -1), one.unsqueeze(0).expand(n, p, -1)):
            _O3F["dedup_calls"] += 1
            return _o3f_vision_forward(self, one, grid_thw[:1]).repeat(n, 1)
    return _o3f_vision_forward(self, hidden_states, grid_thw)


if O3F_FAST:
    _o3f_mq.Qwen2_5_VisionTransformerPretrainedModel.forward = _o3f_vision_forward_dedup


def _o3f_lm_head_pre_hook(module, args):
    k = _O3F["keep"]
    if k is not None and args[0].dim() == 3 and args[0].shape[1] > k:
        return (args[0][:, -k:, :],) + tuple(args[1:])
    return None


def o3f_install_hooks(*models):
    for m in models:
        if m is not None:
            getattr(m, "module", m).lm_head.register_forward_pre_hook(_o3f_lm_head_pre_hook)


@_o3f_contextmanager
def o3f_fast(keep):
    """Inside the block (O3_FAST=1 only): vision dedup on, lm_head on the last `keep` positions only."""
    if not O3F_FAST:
        yield
        return
    old = (_O3F["dedup"], _O3F["keep"])
    _O3F["dedup"], _O3F["keep"] = True, keep
    try:
        yield
    finally:
        _O3F["dedup"], _O3F["keep"] = old


def _o3f_prefill_shared(model, prompt_inputs, num_generations):
    """KV cache of prompt[:-1] computed once (batch 1), repeated for the group. Sets model.rope_deltas as the first
    step of generate() would; generate() then processes the last prompt token for all sequences."""
    ids, mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
    assert ids.shape[0] == 1, ids.shape
    rest = {k: v for k, v in prompt_inputs.items() if k not in ("input_ids", "attention_mask")}
    cache = _O3fDynamicCache()
    with torch.no_grad():
        model.rope_deltas = None
        model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], past_key_values=cache, use_cache=True,
              cache_position=torch.arange(ids.shape[1] - 1, device=ids.device), return_dict=True, **rest)
    cache.batch_repeat_interleave(num_generations)
    return cache


def o3f_generate_shared_prefix(model, prompt_inputs, generation_config, num_generations):
    """= model.generate(**prompt_inputs, generation_config) with num_return_sequences=G on one prompt."""
    assert generation_config.num_return_sequences == num_generations
    cache = _o3f_prefill_shared(model, prompt_inputs, num_generations)
    cfg = _o3f_copy.deepcopy(generation_config)
    cfg.num_return_sequences = 1  # the inputs below are already repeated G times
    return model.generate(input_ids=prompt_inputs["input_ids"].repeat(num_generations, 1),
                          attention_mask=prompt_inputs["attention_mask"].repeat(num_generations, 1),
                          past_key_values=cache, generation_config=cfg)


def _o3f_rank():
    return _o3_os.environ.get("RANK", "0")


def o3f_check_prefix(model, prompt_inputs, num_generations):
    """First-token logits: 8 pre-filled copies (what generate() does) vs the shared pre-fill."""
    ids, mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
    g, n = num_generations, ids.shape[1]
    kw = {"pixel_values_videos": prompt_inputs["pixel_values_videos"].repeat(g, 1),
          "video_grid_thw": prompt_inputs["video_grid_thw"].repeat(g, 1)}
    if prompt_inputs.get("second_per_grid_ts") is not None:
        kw["second_per_grid_ts"] = list(prompt_inputs["second_per_grid_ts"]) * g
    with torch.no_grad(), o3f_fast(keep=1):  # (vision dedup is on in both; o3f_check_logps covers it)
        model.rope_deltas = None
        full = model(input_ids=ids.repeat(g, 1), attention_mask=mask.repeat(g, 1), return_dict=True,
                     **kw).logits[:, -1].float()
        cache = _o3f_prefill_shared(model, prompt_inputs, g)
        shared = model(input_ids=ids[:, -1:].repeat(g, 1), attention_mask=mask.repeat(g, 1), past_key_values=cache,
                       use_cache=True, cache_position=torch.tensor([n - 1], device=ids.device),
                       return_dict=True).logits[:, -1].float()
        model.rope_deltas = None
    d = (full - shared).abs()
    pf, ps = full.softmax(-1), shared.softmax(-1)
    print(f"[o3check] r{_o3f_rank()} first-token logits, {g} pre-filled copies vs shared pre-fill: "
          f"max|d|={d.max().item():.3e} mean|d|={d.mean().item():.3e} max|dp|={(pf - ps).abs().max().item():.3e} "
          f"argmax equal={bool((full.argmax(-1) == shared.argmax(-1)).all())}", flush=True)


def o3f_check_logps(trainer, fast_logps, ids, mask, pv, thw, prompt_length, completion_mask):
    """Reference-model completion log-probs: full original path vs the O3_FAST path already computed."""
    with torch.inference_mode():
        full = trainer._get_per_token_logps(trainer.ref_model, ids, mask, pv, thw)[:, prompt_length - 1:]
    m = completion_mask.bool()
    d = (full.float() - fast_logps.float()).abs()[m]
    print(f"[o3check] r{_o3f_rank()} ref completion log-probs, full path vs O3_FAST ({int(m.sum())} tokens): "
          f"max|d|={d.max().item():.3e} mean|d|={d.mean().item():.3e} vision dedup calls={_O3F['dedup_calls']}",
          flush=True)


class _O3fTimer:
    def __init__(self):
        self.t = {}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.t0 = self.last = _o3f_time.time()

    def __call__(self, name):
        torch.cuda.synchronize()
        now = _o3f_time.time()
        self.t[name] = self.t.get(name, 0.0) + now - self.last
        self.last = now


def _o3f_noop(name):
    pass

'''


def edit(path, old, new, count=1):
    s = open(path, encoding='utf-8').read()
    n = s.count(old)
    assert n == count, f'{path}: expected {count} match(es), found {n}:\n{old[:200]}'
    s = s.replace(old, new)
    open(path, 'w', encoding='utf-8').write(s)


def main(root):
    tr = os.path.join(root, 'src/open_r1/trainer/grpo_trainer_video.py')
    s = open(tr, encoding='utf-8').read()
    assert 'o3_text_first' in s, f'{tr}: needs the O3 patch (patch_tz.py) first'
    assert 'O3F_FAST' not in s, f'{tr}: already fast-patched'

    edit(tr, '\nclass Qwen2VLGRPOTrainer_Video(Trainer):', FAST_HELPER + '\nclass Qwen2VLGRPOTrainer_Video(Trainer):')

    # completion log-probs: targets aligned with the positions lm_head was run on (no-op when it ran on all of them)
    edit(tr, '''        input_ids = input_ids[:, 1:]  # (B, L-1), exclude the first input ID since we don't have logits for it
''', '''        input_ids = input_ids[:, 1:]  # (B, L-1), exclude the first input ID since we don't have logits for it
        if O3F_FAST:  # lm_head may have run on the last positions only (o3f_fast); align the targets with them
            input_ids = input_ids[:, input_ids.size(1) - logits.size(1):]
''')

    # profiling wrapper around one micro-step (generation, forwards, backward and, at the boundary, optimizer step)
    edit(tr, '''    def make_conversation_video(self, example):''', '''    def training_step(self, *args, **kwargs):
        if not O3F_PROFILE:
            return super().training_step(*args, **kwargs)
        self._o3f_t = timer = _O3fTimer()
        loss = super().training_step(*args, **kwargs)
        timer("bwd_opt")
        total = timer.last - timer.t0
        print(f"[o3prof] r{_o3f_rank()} gstep={self.state.global_step} "
              + " ".join(f"{k}={v:.2f}" for k, v in timer.t.items())
              + f" total={total:.2f} peakGB={torch.cuda.max_memory_allocated() / 2**30:.1f} {getattr(self, '_o3f_info', '')}",
              flush=True)
        self._o3f_t = None
        return loss

    def make_conversation_video(self, example):''')

    edit(tr, '''        prompt_inputs = super()._prepare_inputs(prompt_inputs)
''', '''        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        _o3f_tick = getattr(self, "_o3f_t", None) or _o3f_noop
        _o3f_tick("prep")
        if O3F_FAST and not getattr(self, "_o3f_hooked", False):
            self._o3f_hooked = True
            o3f_install_hooks(self.accelerator.unwrap_model(model), self.ref_model)
''')

    edit(tr, '''        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            prompt_completion_ids = unwrapped_model.generate(**prompt_inputs, generation_config=self.generation_config)
''', '''        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            if O3F_CHECK and O3F_PREFIX and not getattr(self, "_o3f_checked_prefix", False):
                self._o3f_checked_prefix = True
                o3f_check_prefix(unwrapped_model, prompt_inputs, self.num_generations)
                _o3f_tick("check")
            with o3f_fast(keep=1):
                if O3F_PREFIX:
                    prompt_completion_ids = o3f_generate_shared_prefix(unwrapped_model, prompt_inputs, self.generation_config, self.num_generations)
                else:
                    prompt_completion_ids = unwrapped_model.generate(**prompt_inputs, generation_config=self.generation_config)
''')

    edit(tr, '''        # Mask everything after the first EOS token
''', '''        _o3f_tick("gen")
        # Mask everything after the first EOS token
''')

    edit(tr, '''        per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
        # Get rid of the prompt (-1 because of the shift done in get_per_token_logps)
        per_token_logps = per_token_logps[:, prompt_length - 1 :]
''', '''        n_completion = completion_ids.size(1)
        with o3f_fast(keep=n_completion + 1):
            per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
        # Get rid of the prompt (-1 because of the shift done in get_per_token_logps)
        per_token_logps = per_token_logps[:, -n_completion:] if O3F_FAST else per_token_logps[:, prompt_length - 1 :]
        _o3f_tick("pol_fwd")
''')

    edit(tr, '''        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(self.ref_model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
            else:
                with self.accelerator.unwrap_model(model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
        ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1 :]
''', '''        with torch.inference_mode(), o3f_fast(keep=n_completion + 1):
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(self.ref_model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
            else:
                with self.accelerator.unwrap_model(model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, attention_mask, pixel_values_videos, video_grid_thw)
        ref_per_token_logps = ref_per_token_logps[:, -n_completion:] if O3F_FAST else ref_per_token_logps[:, prompt_length - 1 :]
        _o3f_tick("ref_fwd")
        if O3F_CHECK and self.ref_model is not None and not getattr(self, "_o3f_checked", False):
            self._o3f_checked = True
            o3f_check_logps(self, ref_per_token_logps, prompt_completion_ids, attention_mask, pixel_values_videos,
                            video_grid_thw, prompt_length, completion_mask)
            _o3f_tick("check")
''')

    edit(tr, '''        return loss

    def log(self''', '''        _o3f_tick("loss")
        if O3F_PROFILE:
            self._o3f_info = (f"P={prompt_length} C={n_completion} vision_dedup_calls={_O3F['dedup_calls']} "
                              f"fast={int(O3F_FAST)} prefix={int(O3F_PREFIX)}")
        return loss

    def log(self''')
    print('patched (fast)', root)


if __name__ == '__main__':
    main(sys.argv[1])
