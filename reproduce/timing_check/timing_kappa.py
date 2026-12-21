#!/usr/bin/env python3
"""timing_kappa.py: duration-stratified midpoint ratios.
kappa = median over videos of pred_mid / true_mid (lenient parser, unparsed = 0); stratified (by duration) bootstrap,
B = 2000, one fixed set of replicate indices shared by all cells (paired for ratios). Pooled CI 95%; per-duration CI
95% (table) and 98.75% (decision, Bonferroni over 4 durations). Three-way verdict in relative mode (ratio to a reference
run of the same checkpoint and sampling) or absolute mode (no reference), tolerance delta from six healthy null runs.
Usage: python3 timing_kappa.py  -> writes OUT/{cells.md, pairs.md, delta.md, results.json}"""
import glob, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import csv,gzip
base=Path(os.environ['VTG_SNAPSHOT'])
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'score'))
from vtg_score_v2 import parse_lenient

R = os.environ.get('VTG_RESULTS', 'results')
OUT = os.environ.get('VTG_TIMING_OUT', 'timing_out')
DIRS = [('timing','data/timing_check')]
DURS = (20, 40, 80, 160)
NB = 2000
SEED = 20261001
Q = 'timer1_default__video_first'


def c(model, stack):
    return f'{model}__{Q}__{stack}'


NULL = [c('qwen25', 'hftf451'), c('qwen25', 'hftf451__rep2'), c('qwen25', 'hftf5meta'), c('qwen25', 'hftf5meta__rep2'),
        c('qwen25', 'vllm011'), c('qwen25', 'vllm011__b1')]

# (test, reference, id, predicted verdict, predicted attribution); id '' = retrospective (not scored)
PAIRS = [
    # retrospective (existing cells)
    (c('qwen25', 'hftf5nometa'), c('qwen25', 'hftf451'), '', None, None),
    (c('qwen25', 'vllm030'), c('qwen25', 'vllm011'), '', None, None),
    (c('qwen25', 'hftf5nometa__ropefix'), c('qwen25', 'hftf451'), '', None, None),
    (c('qwen25', 'hftf5meta__fps105'), c('qwen25', 'hftf451__fps105'), '', None, None),
    (c('qwen25', 'hftf457__fps105'), c('qwen25', 'hftf451__fps105'), '', None, None),
    (c('qwen25', 'hftf5meta__fps105__ropefix'), c('qwen25', 'hftf451__fps105'), '', None, None),
    (c('qwen25', 'hftf457__fps105__ropefix'), c('qwen25', 'hftf451__fps105'), '', None, None),
    (c('qwen25', 'hftf5meta__f32'), c('qwen25', 'vllm011__f32'), '', None, None),
    (c('qwen25', 'hftf5meta__f32__ropefix'), c('qwen25', 'vllm011__f32'), '', None, None),
    (c('tz', 'vllm030'), c('tz', 'vllm011'), '', None, None),
    (c('mimo', 'vllm030'), c('mimo', 'vllm011'), '', None, None),
    (c('qwen3', 'vllm030'), c('qwen3', 'vllm011'), '', None, None),
    (c('qwen3', 'hftf5meta'), c('qwen3', 'vllm011'), '', None, None),
    (c('qwen3', 'hftf5nometa'), c('qwen3', 'vllm011'), '', None, None),
    (c('tl', 'hftf5nometa'), c('tl', 'hftf5meta'), '', None, None),
    # held out (prereg section 3)
    (c('qwen25', 'vllm011__fps07'), c('qwen25', 'hftf451__fps07'), 'H2', 'compatible', None),
    (c('qwen25', 'hftf5meta__fps07'), c('qwen25', 'hftf451__fps07'), 'H3', 'incompatible', 'truncation'),
    (c('qwen25', 'vllm030__fps07'), c('qwen25', 'hftf451__fps07'), 'H4', 'incompatible', 'metadata-default'),
    (c('qwen25', 'vllm011__fps15'), c('qwen25', 'hftf451__fps15'), 'H5', 'compatible', None),
    (c('qwen25', 'hftf5meta__fps15'), c('qwen25', 'hftf451__fps15'), 'H6', 'incompatible', 'truncation'),
    (c('qwen25', 'hftf5meta__f16'), c('qwen25', 'hftf451__f16'), 'H7', 'compatible', None),
    (c('qwen25', 'hftf5meta__f48'), c('qwen25', 'hftf451__f48'), 'H8', 'incompatible', 'truncation'),
    (c('tr1', 'hftf5meta__fps105'), c('tr1', 'hftf451__fps105'), 'H9', 'incompatible', 'truncation'),
    (c('tr1', 'hftf5nometa'), c('tr1', 'hftf451'), 'H10', 'incompatible', 'collapse'),
    (c('vc', 'vllm030'), c('vc', 'vllm011'), 'H11', 'incompatible', 'metadata-default'),
    (c('mimosft', 'vllm030'), c('mimosft', 'vllm011'), 'H12', 'incompatible', 'metadata-default'),
    (c('qwen3', 'hftf5meta__fps105'), c('qwen3', 'vllm011__fps105'), 'H13', 'compatible', None),
    ('ivl3__' + Q + '__hf__fps2_nooverlay', 'ivl3__' + Q + '__hf__fps2', 'H16', 'incompatible', 'none'),
    ('tempura__' + Q + '__hf__fps2_nooverlay', 'tempura__' + Q + '__hf__fps2', 'H17', 'incompatible', 'none'),
]
H14 = [c('qwen25', s) for s in ('hftf451__fps07', 'hftf451__fps15', 'hftf451__f16', 'hftf451__f48')] + \
      [c('tr1', 'hftf451__fps105'), c('tr1', 'hftf451'), c('vc', 'vllm011'), c('mimosft', 'vllm011'), c('qwen3', 'vllm011__fps105')]
H15 = [f'{m}__{Q}__hf__{f}' for m in ('ivl3', 'tempura') for f in ('fps05', 'fps105', 'fps2')]


def med(v):
    v = sorted(v); n = len(v)
    if n == 0:
        return float('nan')
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def pct(v, a):  # two-sided (1-2a) percentile interval, same indexing as mech/canary_kappa.py
    v = sorted(x for x in v if x == x)
    if len(v) < 20:
        return (float('nan'), float('nan'))
    return (v[int(a * len(v))], v[int((1 - a) * len(v)) - 1])


def load(path):
    out = {}
    for r in map(json.loads,gzip.open(path,'rt',encoding='utf8')):
        d = min(DURS, key=lambda x: abs(x - float(r['dur'])))
        p = parse_lenient(r['raw'])
        g = (float(r['gs']) + float(r['ge'])) / 2
        pm = (p[0] + p[1]) / 2 if p else None
        out[int(r['qid'])] = {'d': d, 'x': pm / g if p else 0.0, 'pm': pm, 'fps': float(r.get('fps_used') or 0)}
    return out


cells, src = {}, {}
with (base/'data'/'predictions'/'cells.csv').open(encoding='utf8') as index:
    for entry in csv.DictReader(index):
        name=entry['protocol']
        if entry['benchmark']=='timing' and entry['run']=='timing' and Q in name and entry['n']=='48':
            cells[name]=load(base/entry['file'])
            src[name]=entry['file']
qids = sorted(next(iter(cells.values())))
dur_of = {q: next(iter(cells.values()))[q]['d'] for q in qids}
strata = {d: [q for q in qids if dur_of[q] == d] for d in DURS}
rng = random.Random(SEED)
REP = [{d: [rng.choice(strata[d]) for _ in strata[d]] for d in DURS} for _ in range(NB)]


def kap(cell, idx):
    return med([cells[cell][q]['x'] for q in idx])


def boot(cell):
    """point + replicates of pooled and per-duration kappa."""
    pt = {'all': kap(cell, qids)}
    pt.update({d: kap(cell, strata[d]) for d in DURS})
    reps = {'all': [], **{d: [] for d in DURS}}
    for rp in REP:
        allidx = [q for d in DURS for q in rp[d]]
        reps['all'].append(kap(cell, allidx))
        for d in DURS:
            reps[d].append(kap(cell, rp[d]))
    return pt, reps


BOOT = {k: boot(k) for k in cells}


def ratio_reps(t, r, key):
    a, b = BOOT[t][1][key], BOOT[r][1][key]
    v = [x / y if y > 0 else float('nan') for x, y in zip(a, b)]
    return v, sum(1 for x in v if x != x) / len(v)


def stats(t, r=None):
    """g (pooled and per duration) with CIs; relative if r given."""
    s = {}
    for key in ['all'] + list(DURS):
        if r is None:
            pt = BOOT[t][0][key]; reps = BOOT[t][1][key]; drop = 0.0
        else:
            pr = BOOT[r][0][key]
            pt = BOOT[t][0][key] / pr if pr > 0 else float('nan')
            reps, drop = ratio_reps(t, r, key)
        a95 = pct(reps, .025); a9875 = pct(reps, .00625)
        unrel = drop > 0.05
        s[key] = {'g': pt, 'ci95': a95, 'ci9875': (0.0, float('inf')) if unrel else a9875, 'drop': drop, 'unrel': unrel}
    return s


# ---- delta from the null set
def delta_from(names):
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            v, drop = ratio_reps(a, b, 'all')
            lv = sorted(abs(math.log(x)) for x in v if x == x and x > 0)
            q975 = lv[int(.975 * len(lv)) - 1]
            pr = BOOT[a][0]['all'] / BOOT[b][0]['all']
            per = {d: (BOOT[a][0][d] / BOOT[b][0][d] if BOOT[b][0][d] > 0 else float('nan')) for d in DURS}
            rows.append((a, b, pr, q975, per))
    return max(r[3] for r in rows), rows


avail = [n for n in NULL if n in cells]
DELTA, NULLROWS = delta_from(avail)
PROVISIONAL = len(avail) < len(NULL)
Z = (math.exp(-DELTA), math.exp(DELTA))


def disjoint(ci, lo, hi):
    return ci[1] < lo or ci[0] > hi


def verdict(s):
    lo, hi = Z
    if disjoint(s['all']['ci95'], lo, hi) or any(disjoint(s[d]['ci9875'], lo, hi) for d in DURS):
        return 'incompatible'
    if s['all']['ci95'][0] >= lo and s['all']['ci95'][1] <= hi:
        return 'compatible'
    return 'inconclusive'


def factors(t):
    f = {}
    for d in DURS:
        fps = med([cells[t][q]['fps'] for q in strata[d]])
        spg = 2 / fps if fps > 0 else float('nan')
        f[d] = {'fps': fps, 'trunc': (math.floor(spg) / spg) if spg >= 1 else 0.0, 'meta': fps / 24}
    return f


def collapse(t):
    p20 = [cells[t][q]['pm'] for q in strata[20] if cells[t][q]['pm'] is not None]
    p160 = [cells[t][q]['pm'] for q in strata[160] if cells[t][q]['pm'] is not None]
    if len(p20) < 6 or len(p160) < 6:
        return None
    return med(p160) < 2 * med(p20)


def attribution(t, s):
    f = factors(t)
    out = []
    if collapse(t):
        out.append('collapse')
    for kind in ('trunc', 'meta'):
        fd = {d: f[d][kind] for d in DURS}
        if not any(fd[d] < Z[0] for d in DURS):
            continue
        ok = all(not disjoint(s[d]['ci9875'], fd[d] * Z[0], fd[d] * Z[1]) for d in DURS)
        if ok:
            out.append({'trunc': 'truncation', 'meta': 'metadata-default'}[kind])
    return out or ['none']


def mpm(cell, d):
    v = [cells[cell][q]['pm'] for q in strata[d] if cells[cell][q]['pm'] is not None]
    return med(v) if len(v) >= 6 else float('nan')


def attribution_posthoc(t, s, r=None):
    """POST HOC (not pre-registered), written after seeing provisional results:
    (a) collapse = median predicted midpoint on 160-s videos < 1.5 x that on 80-s videos (a working clock, correct or
        compressed, doubles it), and, in relative mode, the reference does not show the same;
    (b) factor match only on durations where the reference itself times the videos (its kappa_d 98.75% CI overlaps Z);
        needs >= 2 such durations, at least one with f_d < e^-delta. Absolute mode: all durations (as pre-registered)."""
    out = []
    ct = mpm(t, 160) < 1.5 * mpm(t, 80)
    cr = r is not None and mpm(r, 160) < 1.5 * mpm(r, 80)
    if ct and not cr:
        out.append('collapse')
    if r is not None:
        sr = stats(r)
        use = [d for d in DURS if not disjoint(sr[d]['ci9875'], Z[0], Z[1])]
    else:
        use = list(DURS)
    f = factors(t)
    for kind in ('trunc', 'meta'):
        fd = {d: f[d][kind] for d in DURS}
        if len(use) < 2 or not any(fd[d] < Z[0] for d in use):
            continue
        if all(not disjoint(s[d]['ci9875'], fd[d] * Z[0], fd[d] * Z[1]) for d in use):
            out.append({'trunc': 'truncation', 'meta': 'metadata-default'}[kind])
    return (out or ['none']), use


f2 = lambda x: 'nan' if x != x else ('inf' if x == float('inf') else f'{x:.2f}')
f3 = lambda x: 'nan' if x != x else f'{x:.3f}'
fc = lambda ci: f'[{f2(ci[0])}, {f2(ci[1])}]'
if __name__=='__main__':
    os.makedirs(OUT, exist_ok=True)
    res = {'delta': DELTA, 'Z': Z, 'provisional': PROVISIONAL, 'null_used': avail, 'cells': {}, 'pairs': []}

    # ---- delta report
    with open(f'{OUT}/delta.md', 'w') as w:
        w.write(f'delta = {DELTA:.4f} -> Z = [{Z[0]:.3f}, {Z[1]:.3f}]  ({"PROVISIONAL, " if PROVISIONAL else ""}null runs: {len(avail)}/6)\n\n')
        w.write('| run A | run B | pooled ratio | 97.5% of abs(log ratio) | ratio 20/40/80/160 s |\n|---|---|---|---|---|\n')
        for a, b, pr, q, per in NULLROWS:
            w.write(f'| {a.replace("__" + Q, "")} | {b.replace("__" + Q, "")} | {f3(pr)} | {q:.4f} | '
                    + '/'.join(f3(per[d]) for d in DURS) + ' |\n')

    # ---- cell table (absolute mode for every cell)
    with open(f'{OUT}/cells.md', 'w') as w:
        w.write(f'delta {DELTA:.4f}, Z [{Z[0]:.3f}, {Z[1]:.3f}]{" (provisional)" if PROVISIONAL else ""}\n\n')
        w.write('| src | cell | parsed | kappa [95% CI] | 20 s | 40 s | 80 s | 160 s | median pred mid 20/40/80/160 | fps used | absolute verdict | attribution | post-hoc attribution |\n'
                '|---|---|---|---|---|---|---|---|---|---|---|---|---|\n')
        for tag, d in DIRS:
            for k in sorted(cells):
                if not src[k].startswith(d + '/'):
                    continue
                s = stats(k)
                v = verdict(s); at = attribution(k, s) if v == 'incompatible' else []
                ph = attribution_posthoc(k, s)[0] if v == 'incompatible' else []
                npar = sum(1 for q in qids if cells[k][q]['pm'] is not None)
                mp = '/'.join(f'{med([cells[k][q]["pm"] for q in strata[dd] if cells[k][q]["pm"] is not None]):.1f}' for dd in DURS)
                fp = '/'.join(f'{factors(k)[dd]["fps"]:.2f}' for dd in DURS)
                w.write(f'| {tag} | {k.replace("__" + Q, "")} | {npar}/48 | {f2(s["all"]["g"])} {fc(s["all"]["ci95"])} | '
                        + ' | '.join(f'{f2(s[dd]["g"])} {fc(s[dd]["ci95"])}' for dd in DURS)
                        + f' | {mp} | {fp} | {v} | {",".join(at)} | {",".join(ph)} |\n')
                res['cells'][k] = {'src': src[k], 'parsed': npar, 'verdict_abs': v, 'attr_abs': at, 'attr_posthoc': ph,
                                   **{str(kk): {'g': s[kk]['g'], 'ci95': s[kk]['ci95'], 'ci9875': s[kk]['ci9875']} for kk in s}}

    # ---- pairs (relative mode) + prediction scoring
    with open(f'{OUT}/pairs.md', 'w') as w:
        w.write(f'delta {DELTA:.4f}, Z [{Z[0]:.3f}, {Z[1]:.3f}]{" (provisional)" if PROVISIONAL else ""}\n\n')
        w.write('| id | test | reference | ratio pooled [95%] | 20 s [98.75%] | 40 s | 80 s | 160 s | trunc f | meta f | verdict | attribution | predicted | hit | post-hoc attribution [durations used] |\n'
                '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n')
        for t, r, hid, pv, pa in PAIRS:
            if t not in cells or r not in cells:
                w.write(f'| {hid} | {t} | {r} | MISSING ({"test" if t not in cells else ""} {"ref" if r not in cells else ""}) |||||||||||\n')
                res['pairs'].append({'id': hid, 'test': t, 'ref': r, 'missing': True}); continue
            s = stats(t, r); v = verdict(s); at = attribution(t, s) if v == 'incompatible' else []
            ph, use = attribution_posthoc(t, s, r)
            f = factors(t)
            hit = ''
            if hid:
                hit = 'hit' if v == pv and (pa is None or (pa == 'none' and at == ['none']) or (pa != 'none' and pa in at)) else 'MISS'
                if hid in ('H16', 'H17') and v == 'incompatible' and 'collapse' in at:
                    hit = 'MISS'
            w.write(f'| {hid} | {t.replace("__" + Q, "")} | {r.replace("__" + Q, "")} | {f2(s["all"]["g"])} {fc(s["all"]["ci95"])} | '
                    + ' | '.join(f'{f2(s[d]["g"])} {fc(s[d]["ci9875"])}' for d in DURS)
                    + ' | ' + '/'.join(f2(f[d]['trunc']) for d in DURS) + ' | ' + '/'.join(f3(f[d]['meta']) for d in DURS)
                    + f' | {v} | {",".join(at)} | {pv or ""}{"/" + pa if pa else ""} | {hit} | '
                    + (f'{",".join(ph)} [{"/".join(str(d) for d in use)}]' if v == 'incompatible' else '') + ' |\n')
            res['pairs'].append({'id': hid, 'test': t, 'ref': r, 'verdict': v, 'attr': at, 'pred': pv, 'pred_attr': pa, 'hit': hit,
                                 'attr_posthoc': ph if v == 'incompatible' else [], 'posthoc_durs': use,
                                 **{str(kk): {'g': s[kk]['g'], 'ci95': s[kk]['ci95'], 'ci9875': s[kk]['ci9875']} for kk in s}})
        # null pairs as verdicts (H1)
        w.write('\n**H1 null pairs (predicted: none incompatible)**\n\n| A | B | ratio [95%] | verdict |\n|---|---|---|---|\n')
        nin = 0
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                s = stats(avail[i], avail[j]); v = verdict(s); nin += v == 'incompatible'
                w.write(f'| {avail[i].replace("__" + Q, "")} | {avail[j].replace("__" + Q, "")} | {f2(s["all"]["g"])} {fc(s["all"]["ci95"])} | {v} |\n')
        w.write(f'\nH1: {nin} incompatible of {len(avail) * (len(avail) - 1) // 2} -> {"hit" if nin == 0 else "MISS"}\n')
        # H14 / H15: absolute mode references and InternVL overlay cells
        w.write('\n**H14/H15 (absolute mode; predicted never incompatible-with-library-signature; H14 Qwen3 vLLM0.11 1.05 fps compatible)**\n\n')
        for k in H14 + H15:
            if k not in cells:
                w.write(f'- {k}: MISSING\n'); continue
            s = stats(k); v = verdict(s); at = attribution(k, s) if v == 'incompatible' else []
            sig = v == 'incompatible' and at != ['none']
            ok = not sig
            if k == c('qwen3', 'vllm011__fps105'):
                ok = v == 'compatible'
            w.write(f'- {k.replace("__" + Q, "")}: kappa {f2(s["all"]["g"])} {fc(s["all"]["ci95"])}, {v} {",".join(at)} -> {"hit" if ok else "MISS"}\n')
    json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1, default=str)
    for fn in ('delta.md', 'cells.md', 'pairs.md'):
        print(f'===== {fn}'); print(open(f'{OUT}/{fn}').read())
