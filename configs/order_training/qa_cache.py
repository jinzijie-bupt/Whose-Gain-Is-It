#!/usr/bin/env python3
"""qa_cache.py - O3 control: video tensors for the QA examples, without re-encoding videos already preprocessed.

TimeZero's preprocess_dataset.py stores one full video tensor per (video, sentence) example, and its SFT loader reads
<pre>/<split>/<video_id>_<sentence_id>/{video_inputs.pt, video_kwargs.json}. The tensor depends only on the video and
the pixel budget, so every QA example dir is a set of hard links to one tensor per video:
  videos in the O3 grounding subset -> <o3_pre>/train/<video_id>_0 (the exact tensors the grounding runs train on)
  other videos                       -> <new_pre>/train/<video_id>_0 (preprocess_dataset.py run on prep_new_videos.json)
  verify : <new_pre>/eval/<video_id>_0 was produced by the same preprocess run for videos of the O3 subset;
           checks that the tensors and fps are identical to the O3 ones (same code, same parameters, same environment)
  link   : builds <out_pre>/{train,eval}/<video_id>_<i> for every example of train_<N>.json / eval_tiny.json
usage: python qa_cache.py verify <o3_pre> <new_pre>
       python qa_cache.py link <o3_pre> <new_pre> <qa_dir> <out_pre> [--n 2500]
"""
import json, os, sys

FILES = ('video_inputs.pt', 'video_kwargs.json')


def verify(o3_pre, new_pre):
    import torch
    ids = sorted(os.listdir(os.path.join(new_pre, 'eval')))
    assert ids, 'no verification tensors'
    for d in ids:
        a = torch.load(os.path.join(new_pre, 'eval', d, FILES[0]))
        b = torch.load(os.path.join(o3_pre, 'train', d, FILES[0]))
        ka = json.load(open(os.path.join(new_pre, 'eval', d, FILES[1])))
        kb = json.load(open(os.path.join(o3_pre, 'train', d, FILES[1])))
        same = len(a) == len(b) and all(x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))
        print(f'verify {d}: shape {tuple(a[0].shape)} {a[0].dtype} fps {ka["fps"]} identical={same and ka == kb}')
        assert same and ka == kb, d
    print(f'verify ok: {len(ids)} videos re-preprocessed now are identical to the O3 grounding tensors')


def link(o3_pre, new_pre, qa_dir, out_pre, n):
    made = 0
    for split, fn in (('train', f'train_{n}.json'), ('eval', 'eval_tiny.json')):
        for v, r in json.load(open(os.path.join(qa_dir, fn))).items():
            src = os.path.join(o3_pre, 'train', f'{v}_0')
            if not os.path.isfile(os.path.join(src, FILES[0])):
                src = os.path.join(new_pre, 'train', f'{v}_0')
            assert all(os.path.isfile(os.path.join(src, f)) for f in FILES), f'no tensor for {v}'
            for i in range(len(r['sentences'])):
                dst = os.path.join(out_pre, split, f'{v}_{i}')
                os.makedirs(dst, exist_ok=True)
                for f in FILES:
                    t = os.path.join(dst, f)
                    if os.path.exists(t):
                        assert os.path.samefile(t, os.path.join(src, f)), t
                    else:
                        os.link(os.path.join(src, f), t)
                made += 1
    print(f'linked {made} example dirs under {out_pre}')


if __name__ == '__main__':
    if sys.argv[1] == 'verify':
        verify(sys.argv[2], sys.argv[3])
    else:
        n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 2500
        link(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], n)
