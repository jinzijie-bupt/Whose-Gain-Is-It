#!/usr/bin/env python3
"""check_qa_collate.py - CPU dry run of the patched TimeZero SFT data path (loader -> convert_example -> collate_fn)
on the first examples of a training json, with the O3_* switches taken from the environment. Prints the chat text
around the video and the supervised tokens, so the control's prompt and loss mask can be checked before training.
usage: CUDA_VISIBLE_DEVICES= O3_ORDER=VF O3_TEMPLATE=qa O3_SFT_LOSS=answer \
       python check_qa_collate.py <TimeZero copy> <model dir> <train.json> <eval.json> <video_dir> <pre_dir> [k]
"""
import importlib.util, random, sys

W, model, train, ev, vdir, pre = sys.argv[1:7]
k = int(sys.argv[7]) if len(sys.argv) > 7 else 2
spec = importlib.util.spec_from_file_location('o3_sft', f'{W}/src/open_r1/sft.py')
sft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sft)
from transformers import AutoProcessor
sft.processor = AutoProcessor.from_pretrained(model)
random.seed(1)
ds = sft.load_json_dataset(train, ev, vdir, pre)['train']
print('examples', len(ds))
for i in range(k):
    ex = ds.__getitems__([i])
    batch = sft.collate_fn(ex)
    ids, lab = batch['input_ids'][0], batch['labels'][0]
    tok = sft.processor.tokenizer
    vid = tok.convert_tokens_to_ids(sft.processor.video_token)
    keep = [j for j in range(len(ids)) if ids[j] != vid or j == 0 or ids[j - 1] != vid]  # one video token per run
    txt = tok.decode(ids[keep]).replace(sft.processor.video_token, f'<VIDEO x{(ids == vid).sum().item()}>')
    print(f'--- example {i}: {ex[0]["preprocessed_path"]}  seq {len(ids)} tokens')
    print(repr(txt))
    print('supervised:', repr(tok.decode(ids[lab != -100])))
