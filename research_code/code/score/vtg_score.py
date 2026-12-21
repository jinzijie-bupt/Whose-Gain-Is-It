#!/usr/bin/env python3
"""vtg_score.py - offline parsing + scoring of vtg_gen.py outputs (no GPU, no torch).

Parsers (the parser is itself a protocol factor):
  strict   only the format the prompt asked for: '<a> to <b>' / '[(a, b)]', inside <answer> tags when the output has them
  lenient  first time-like pair anywhere in the answer region: plain seconds, mm:ss(.ff), hh:mm:ss, 'a - b', 'from a to b'
Abstention: strict = the verbatim string 'There are none.'; wide = any refusal wording (kept apart from parse failure).
Point hit (format-free localization): the midpoint of the lenient pair, or else the first single time in the answer,
falls inside the GT span. Separates 'found the moment' from 'answered in the asked format'.
Unparsed outputs count as misses. Intervals are 95% bootstrap over videos.
v2 (2026-09-30): every time token is matched whole (see _L/_R). v1 let a number regex match a fragment of a longer
token, e.g. strict 'a - b' read '00:08 - 00:12' as '08 - 00' = (8, 0). Optional template-echo flag (--echo).
Usage: python vtg_score.py out1.json [out2.json ...] [--parser strict|lenient|both] [--B 2000] [--echo]
"""
import argparse, json, os, random, re

# v2: a time token must be whole: not preceded by a digit, 'digit:' or 'digit.', and not followed by a digit or ':digit'
# So no number regex can take the '08' of '00:08', the '5' of '1:5' or of '00:08.5', or the '54' of '12.54' on its own.
_L = r'(?<!\d)(?<!\d:)(?<!\d\.)'
_R = r'(?!\d)(?!:\d)'
NUM = _L + r'(\d+(?:\.\d+)?)' + _R
TIME = _L + r'(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?)' + _R
REFUSAL = re.compile(r"there (?:are|is) none|no (?:such|matching|relevant) (?:event|moment|segment)|does not (?:occur|appear|happen)|"
                     r"not (?:present|shown|found) in the video|cannot (?:find|locate|determine)|unable to (?:find|locate|determine)", re.I)


def to_sec(t):
    if ':' in t:
        parts = [float(x) for x in t.split(':')]
        s = 0.0
        for x in parts:
            s = s * 60 + x
        return s
    return float(t)


def answer_region(raw):
    m = re.search(r'<answer>(.*?)</answer>', raw, re.I | re.S)
    if m:
        return m.group(1)
    m = re.search(r'</think>(.*)$', raw, re.I | re.S)  # reasoning outputs without answer tags
    return m.group(1) if m else raw


MMSS = _L + r'(\d{1,2}:\d{2}(?:\.\d+)?)' + _R
STRICT = {  # fmt -> pattern for exactly the format the prompt asked for
    'a_to_b': NUM + r'\s*to\s*' + NUM,
    'tuples': r'\[\s*\(\s*' + NUM + r'\s*,\s*' + NUM + r'\s*\)',
    'a_dash_b': NUM + r'\s*-\s*' + NUM,
    'bracket': r'\[\s*' + NUM + r'\s*,\s*' + NUM + r'\s*\]',
    'mmss': MMSS + r'\D{1,12}?' + MMSS,
    'boxed_mmss': r'\\boxed\{\s*\[\s*' + MMSS + r'\s*,\s*' + MMSS + r'\s*\]\s*\}',
}


def parse_strict(raw, fmt):
    if fmt == 'free':  # the prompt names no format: strict falls back to the lenient reader
        return parse_lenient(raw)
    m = re.search(STRICT[fmt], answer_region(raw), re.I)
    return (to_sec(m.group(1)), to_sec(m.group(2))) if m else None


def parse_lenient(raw, fmt=None):
    tgt = answer_region(raw)
    m = re.search(TIME + r'\s*(?:s|sec|secs|seconds)?\s*(?:to|-|–|—|and|,|~)\s*' + TIME, tgt, re.I)
    if not m:
        return None
    return (to_sec(m.group(1)), to_sec(m.group(2)))


def parse_point(raw):
    p = parse_lenient(raw)
    if p is not None:
        return (p[0] + p[1]) / 2
    m = re.search(TIME, answer_region(raw))
    return to_sec(m.group(1)) if m else None


def iou(p, g):
    s, e = sorted(p)
    inter = max(0.0, min(e, g[1]) - max(s, g[0]))
    union = max(e, g[1]) - min(s, g[0])
    return inter / union if union > 0 else 0.0


def example_span(prompt_text):
    """v2: the example answer span a template quotes after 'For example' (e.g. '12.54 to 17.83'), or None."""
    m = re.search(r'for example', prompt_text or '', re.I)
    return parse_lenient(prompt_text[m.end():]) if m else None


def is_echo(p, example):
    """v2: the parsed (unclipped) pair equals the template's example span."""
    return p is not None and example is not None and abs(p[0] - example[0]) < 1e-6 and abs(p[1] - example[1]) < 1e-6


def score_rows(rows, fmt, parser, example=None, echo_miss=False):
    """example: the prompt's example span (example_span(); None = echo flag off, output identical to v1's keys).
    With example set, each row gets 'echo' (this parser's pair equals the example) and 'pt_echo' (the lenient pair does);
    echo_miss=True additionally scores echoes as misses (iou 0; ptHit False when the lenient pair is an echo)."""
    per = []
    for r in rows:
        f = parse_strict if parser == 'strict' else parse_lenient
        p = f(r['raw'], fmt)
        echo = is_echo(p, example)
        dur = float(r.get('dur') or 0)
        if p is not None and dur > 0:
            p = (max(0.0, min(p[0], dur)), max(0.0, min(p[1], dur)))
        gt = (float(r['gs']), min(float(r['ge']), dur) if dur > 0 else float(r['ge']))
        v = iou(p, gt) if p is not None else 0.0
        pt = parse_point(r['raw'])
        d = {'video': r['video'], 'iou': v, 'parsed': p is not None,
             'pt_hit': pt is not None and gt[0] <= pt <= gt[1],
             'abst_strict': r['raw'].strip() == 'There are none.' or answer_region(r['raw']).strip() == 'There are none.',
             'abst_wide': bool(REFUSAL.search(r['raw']))}
        if example is not None:
            d['echo'] = echo
            d['pt_echo'] = is_echo(parse_lenient(r['raw']), example)
            if echo_miss:
                if echo:
                    d['iou'] = 0.0
                if d['pt_echo']:
                    d['pt_hit'] = False
        per.append(d)
    return per


def summarize(per):
    n = len(per)
    out = {'n': n}
    for th in (0.3, 0.5, 0.7):
        out[f'R@{th}'] = sum(x['iou'] >= th for x in per) / n
    out['mIoU'] = sum(x['iou'] for x in per) / n
    out['parse'] = sum(x['parsed'] for x in per) / n
    out['pt_hit'] = sum(x['pt_hit'] for x in per) / n
    out['abst_strict'] = sum(x['abst_strict'] for x in per) / n
    out['abst_wide'] = sum(x['abst_wide'] for x in per) / n
    return out


def boot_ci(per, key_fn, B=2000, seed=0):
    by = {}
    for x in per:
        by.setdefault(x['video'], []).append(x)
    vids = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        s = [x for v in (rng.choice(vids) for _ in vids) for x in by[v]]
        vals.append(key_fn(s))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--parser', choices=['strict', 'lenient', 'both'], default='both')
    ap.add_argument('--B', type=int, default=0, help='bootstrap resamples for the R@0.5 interval (0 = skip)')
    ap.add_argument('--echo', action='store_true', help="v2: also report answers equal to the template's example span, "
                    'and the scores with those answers counted as misses')
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    PR = json.load(open(os.path.join(here, 'prompts.json'), encoding='utf-8'))
    for f in a.files:
        if f.endswith('.meta.json'):
            continue
        rows = json.load(open(f, encoding='utf-8'))
        meta = json.load(open(f + '.meta.json', encoding='utf-8')) if os.path.exists(f + '.meta.json') else {}
        fmt = meta.get('fmt')
        if fmt is None:
            here = os.path.dirname(os.path.abspath(__file__))
            pr = json.load(open(os.path.join(here, 'prompts.json'), encoding='utf-8'))
            fmt = pr.get(meta.get('args', {}).get('prompt', ''), {}).get('fmt', 'a_to_b')
        for parser in (['strict', 'lenient'] if a.parser == 'both' else [a.parser]):
            per = score_rows(rows, fmt, parser)
            s = summarize(per)
            ci = ''
            if a.B:
                lo, hi = boot_ci(per, lambda z: sum(x['iou'] >= 0.5 for x in z) / len(z), a.B)
                ci = f' [{lo:.3f},{hi:.3f}]'
            print(f"{os.path.basename(f):70s} {parser:7s} n={s['n']} R@.3={s['R@0.3']:.3f} R@.5={s['R@0.5']:.3f}{ci} "
                  f"R@.7={s['R@0.7']:.3f} mIoU={s['mIoU']:.3f} parse={s['parse']:.3f} pt={s['pt_hit']:.3f} abst={s['abst_strict']:.3f}/{s['abst_wide']:.3f}")
            if a.echo:
                ex = example_span(PR.get(meta.get('args', {}).get('prompt', ''), {}).get('text', ''))
                if ex is None:
                    print(f"{'':70s} {parser:7s} echo: prompt has no example span")
                    continue
                pe = score_rows(rows, fmt, parser, ex, echo_miss=True)
                se = summarize(pe)
                print(f"{'':70s} {parser:7s} echo {ex}: {sum(x['echo'] for x in pe)} answers "
                      f"({sum(x['echo'] and y['iou'] >= 0.5 for x, y in zip(pe, per))} were R@0.5 hits); as misses: "
                      f"R@.5={se['R@0.5']:.3f} mIoU={se['mIoU']:.3f} pt={se['pt_hit']:.3f}")


if __name__ == '__main__':
    main()


# =====================================================================================================================
# ext1_integration override (appended to a COPY of code_v2/vtg_score.py; code_v2 itself is untouched), 2026-10-01.
# Lenient parser = "lenient+ext1": the frozen code_v2 lenient pair if it parses; otherwise tier 1 of the parser_audit
# extension (code_v3_parser/vtg_score_ext.py, md5 c655a90f..., identical to review_fix/parser_audit/code_dev_parser_audit/).
# Strict parsing is unchanged, including fmt 'free' (strict = FROZEN lenient). ptHit (parse_point) uses the ext1 lenient
# pair. Template example spans (echo flag) are read with the frozen lenient parser, as before.
# Equivalent to review_fix/stats2/scripts/s2lib.py with S2_LENIENT=ext1 (_LEN = parse_ext(raw, 0.0, 1)[0]).
# =====================================================================================================================
import sys as _sys
import types as _types

_FROZEN_parse_lenient = parse_lenient
_FROZEN_parse_strict = parse_strict
_saved_path = list(_sys.path)
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtg_score_ext as _E  # noqa: E402
_sys.path[:] = _saved_path
# the extension must call the FROZEN lenient parser first (no recursion into this override)
_E.V = _types.SimpleNamespace(parse_lenient=_FROZEN_parse_lenient, answer_region=answer_region, to_sec=to_sec, TIME=TIME)
LENIENT_PARSER = 'ext1'


def parse_lenient(raw, fmt=None):  # noqa: F811
    return _E.parse_ext(raw, 0.0, 1)[0]


def parse_strict(raw, fmt):  # noqa: F811
    if fmt == 'free':
        return _FROZEN_parse_lenient(raw)
    return _FROZEN_parse_strict(raw, fmt)


def example_span(prompt_text):  # noqa: F811
    m = re.search(r'for example', prompt_text or '', re.I)
    return _FROZEN_parse_lenient(prompt_text[m.end():]) if m else None
