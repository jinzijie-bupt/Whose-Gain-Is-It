#!/usr/bin/env python3
"""make_subset.py - fixed training subset for the O3 order experiment, in TimeZero's annotation format.

Draws N (video, sentence) pairs from TimeZero's Charades train.json with a fixed seed, keeps only pairs whose
video exists locally, and writes them back in the same {video_id: {duration, timestamps, sentences}} format.
Also writes a tiny eval file (their loader always reads one; eval is off in training).
usage: python make_subset.py <train.json> <video_dir> <out_dir> [--n 2500] [--seed 20261125]
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument('train'); ap.add_argument('video_dir'); ap.add_argument('out')
ap.add_argument('--n', type=int, default=2500); ap.add_argument('--seed', type=int, default=20261125)
a = ap.parse_args()
d = json.load(open(a.train))
pairs = [(v, i) for v, r in d.items() for i in range(len(r['sentences']))
         if os.path.isfile(os.path.join(a.video_dir, v + '.mp4'))]
print(f'{sum(len(r["sentences"]) for r in d.values())} pairs in train.json, {len(pairs)} with a local video')
rng = random.Random(a.seed)
pick = sorted(rng.sample(pairs, a.n))
out = {}
for v, i in pick:
    r = out.setdefault(v, {'duration': d[v]['duration'], 'timestamps': [], 'sentences': []})
    r['timestamps'].append(d[v]['timestamps'][i]); r['sentences'].append(d[v]['sentences'][i])
os.makedirs(a.out, exist_ok=True)
json.dump(out, open(os.path.join(a.out, f'train_{a.n}.json'), 'w'))
ev = dict(list(out.items())[:4])
json.dump(ev, open(os.path.join(a.out, 'eval_tiny.json'), 'w'))
print(f'wrote {a.n} pairs over {len(out)} videos -> {a.out}/train_{a.n}.json (+ eval_tiny.json, {sum(len(r["sentences"]) for r in ev.values())} pairs)')
