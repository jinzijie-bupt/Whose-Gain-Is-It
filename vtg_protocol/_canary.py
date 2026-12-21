#!/usr/bin/env python3
"""make_canary.py - temporal canary set: real Charades footage (looped to a target length) with one inserted
full-screen solid-red segment at a known time. A pipeline whose clock is right puts the answer near the red span
at every length; a pipeline that mis-states frame timing (e.g. the 24-fps default, x1/12) shows up as a
predicted-vs-true slope far from 1, independent of library version or prompt.
Writes <out>/videos/canary_XXX.mp4 and <out>/canary.json in the TimeLens-Bench layout
({vid: {duration, queries, spans}}), so vtg_gen.py loads it with the 'timelens' loader.
Usage: python make_canary.py --src /path/Charades_v1_480 --out /path/canary [--per-len 12] [--seed 0]
"""
import argparse, json, os, random

import cv2
import numpy as np

LENGTHS = (20, 40, 80, 160)  # seconds; Charades-STA videos are ~30 s, TimeLens-QVH ~150 s
FPS = 30
W, H = 640, 360
QUERIES = ('The screen turns completely red.', 'The whole frame becomes solid red.')


def read_frames(path, max_frames):
    cap = cv2.VideoCapture(path)
    out = []
    while len(out) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, (W, H)))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-len', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    vdir = os.path.join(a.out, 'videos')
    os.makedirs(vdir, exist_ok=True)
    pool = sorted(f for f in os.listdir(a.src) if f.endswith('.mp4'))
    if not pool: raise ValueError('No MP4 sources')
    ann, k = {}, 0
    red = np.zeros((H, W, 3), np.uint8)
    red[:, :, 2] = 255  # BGR
    for L in LENGTHS:
        for i in range(a.per_len):
            n = L * FPS
            src = read_frames(os.path.join(a.src, rng.choice(pool)), 40 * FPS)
            tries = 0
            while len(src) < 2 * FPS:  # skip unreadable / very short sources
                tries += 1
                if tries > 100: raise ValueError('No readable footage')
                src = read_frames(os.path.join(a.src, rng.choice(pool)), 40 * FPS)
            ev = rng.uniform(0.08, 0.2) * L  # event length 8-20 % of the video
            s = rng.uniform(0.02 * L, L - ev - 0.02 * L)  # position uniform over the video
            e = s + ev
            name = f'canary_{k:03d}'
            w = cv2.VideoWriter(os.path.join(vdir, name + '.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
            if not w.isOpened(): raise OSError('Video encoder unavailable')
            for t in range(n):
                sec = t / FPS
                w.write(red if s <= sec < e else src[t % len(src)])
            w.release()
            ann[name] = {'duration': float(L), 'queries': [QUERIES[k % 2]], 'spans': [[round(s, 2), round(e, 2)]]}
            k += 1
            print(name, L, round(s, 2), round(e, 2), flush=True)
    json.dump(ann, open(os.path.join(a.out, 'canary.json'), 'w'), indent=1)
    print('wrote', k, 'videos')


if __name__ == '__main__':
    main()
