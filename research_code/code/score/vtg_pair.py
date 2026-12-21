#!/usr/bin/env python3
"""vtg_pair.py A.json B.json [--parser strict|lenient] [--B 2000]: paired comparison of two vtg_gen outputs on the same questions.
Reports B - A for R@0.5 and mIoU with a 95% bootstrap interval over videos, plus how many answers are identical
and how many questions flip hit->miss / miss->hit. Rows are matched by qid; unmatched qids are reported, not dropped silently."""
import argparse, json, os, random
from vtg_score import parse_strict, parse_lenient, iou


def per_q(path, parser):
    rows = json.load(open(path, encoding='utf-8'))
    here = os.path.dirname(os.path.abspath(__file__))
    meta = json.load(open(path + '.meta.json', encoding='utf-8')) if os.path.exists(path + '.meta.json') else {}
    fmt = json.load(open(os.path.join(here, 'prompts.json'), encoding='utf-8')).get(meta.get('args', {}).get('prompt', ''), {}).get('fmt', 'a_to_b')
    out = {}
    for r in rows:
        p = (parse_strict(r['raw'], fmt) if parser == 'strict' else parse_lenient(r['raw']))
        dur = float(r.get('dur') or 0)
        if p is not None and dur > 0:
            p = (max(0.0, min(p[0], dur)), max(0.0, min(p[1], dur)))
        gt = (float(r['gs']), min(float(r['ge']), dur) if dur > 0 else float(r['ge']))
        out[int(r['qid'])] = {'video': r['video'], 'iou': iou(p, gt) if p else 0.0, 'pred': p}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--parser', choices=['strict', 'lenient'], default='strict')
    ap.add_argument('--B', type=int, default=2000)
    x = ap.parse_args()
    A, Bq = per_q(x.a, x.parser), per_q(x.b, x.parser)
    common = sorted(set(A) & set(Bq))
    if len(common) != len(A) or len(common) != len(Bq):
        print(f'[pair] WARNING: {len(A)} vs {len(Bq)} rows, {len(common)} shared qids')
    d = [(A[q]['video'], (Bq[q]['iou'] >= .5) - (A[q]['iou'] >= .5), Bq[q]['iou'] - A[q]['iou']) for q in common]
    n = len(d)
    same = sum(A[q]['pred'] == Bq[q]['pred'] for q in common)
    h2m = sum(A[q]['iou'] >= .5 > Bq[q]['iou'] for q in common)
    m2h = sum(Bq[q]['iou'] >= .5 > A[q]['iou'] for q in common)
    by = {}
    for v, dr, dm in d:
        by.setdefault(v, []).append((dr, dm))
    vids = sorted(by); rng = random.Random(0); bs_r, bs_m = [], []
    for _ in range(x.B):
        s = [t for v in (rng.choice(vids) for _ in vids) for t in by[v]]
        bs_r.append(sum(t[0] for t in s) / len(s)); bs_m.append(sum(t[1] for t in s) / len(s))
    bs_r.sort(); bs_m.sort()
    lo, hi = int(0.025 * x.B), int(0.975 * x.B) - 1
    ra = sum(A[q]['iou'] >= .5 for q in common) / n; rb = sum(Bq[q]['iou'] >= .5 for q in common) / n
    print(f'{os.path.basename(x.a)} -> {os.path.basename(x.b)} ({x.parser}, n={n}, {len(vids)} videos)')
    print(f'  R@0.5 {ra:.3f} -> {rb:.3f}  delta {100*(rb-ra):+.1f} pts [{100*bs_r[lo]:+.1f}, {100*bs_r[hi]:+.1f}]')
    print(f'  mIoU  delta {100*sum(t[2] for t in d)/n:+.1f} pts [{100*bs_m[lo]:+.1f}, {100*bs_m[hi]:+.1f}]')
    print(f'  identical predictions {same}/{n}; hit->miss {h2m}, miss->hit {m2h}')


if __name__ == '__main__':
    main()
