#!/usr/bin/env python3
"""test_vtg_score.py [path/to/v1/vtg_score.py]: unit tests for the v2 scorer (this directory), side by side with v1.
Run: python3 test_vtg_score.py path/to/v1/vtg_score.py   (exit 0 = all v2 expectations hold)."""
import importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v2 = load('vtg_v2', os.path.join(HERE, 'vtg_score.py'))
v1 = load('vtg_v1', sys.argv[1]) if len(sys.argv) > 1 else None

# (raw output, fmt, expected v2 strict, expected v2 lenient)
CASES = [
    ('00:08 - 00:12', 'a_dash_b', None, (8, 12)),
    ('The event happens in the 00:08 - 00:12 seconds.', 'a_dash_b', None, (8, 12)),
    ('1:05 to 1:20', 'a_to_b', None, (65, 80)),
    ('1:05 to 1:20', 'mmss', (65, 80), (65, 80)),
    ('12.5 - 17.0 seconds', 'a_dash_b', (12.5, 17.0), (12.5, 17.0)),
    ('The event happens in 22.4 - 28.0 seconds.', 'a_dash_b', (22.4, 28.0), (22.4, 28.0)),
    ('[00:08, 00:12]', 'bracket', None, (8, 12)),
    ('[00:08, 00:12]', 'mmss', (8, 12), (8, 12)),
    ('[8.0, 12.5]', 'bracket', (8.0, 12.5), (8.0, 12.5)),
    ('\\boxed{[01:54, 02:54]}', 'boxed_mmss', (114, 174), (114, 174)),
    ('The answer is \\boxed{[00:05.5, 00:09]}', 'boxed_mmss', (5.5, 9), (5.5, 9)),
    ('from 5 to 9.5s', 'a_to_b', (5, 9.5), (5, 9.5)),
    ('from 5s to 9.5s', 'a_to_b', None, (5, 9.5)),          # strict a_to_b never accepted a unit between (unchanged)
    ('[(12.54, 17.83), (20.0, 25.0)]', 'tuples', (12.54, 17.83), (12.54, 17.83)),
    ('<answer>[(3.2, 8.9)]</answer>', 'tuples', (3.2, 8.9), (3.2, 8.9)),
    ('[(00:03, 00:08)]', 'tuples', None, (3, 8)),
    ('<think>it is around 00:08 - 00:12</think><answer>8.00 to 12.00</answer>', 'a_to_b', (8, 12), (8, 12)),
    ('<think>long reasoning 1:05</think> 00:08 - 00:12', 'a_dash_b', None, (8, 12)),
    ('<think>x</think><answer>00:08 - 00:12 (8.0 - 12.0 s)</answer>', 'a_dash_b', (8.0, 12.0), (8, 12)),
    ('00:01:05 to 00:01:20', 'mmss', None, (65, 80)),        # hh:mm:ss is not the asked mm:ss (v1 read (65, 1))
    ('00:01:05 to 00:01:20', 'a_to_b', None, (65, 80)),
    ('1:5 - 1:9', 'a_dash_b', None, None),                   # malformed m:s: no fragment is taken as seconds
    ('00:08.5 - 12', 'a_dash_b', None, (8.5, 12)),           # the fraction of an mm:ss.f token is not a number
    ('22.00 to 28.00.00', 'a_to_b', (22, 28), (22, 28)),     # garbled trailing '.00' read as before (unchanged)
    ('Answer:12.5 to 17.0', 'a_to_b', (12.5, 17.0), (12.5, 17.0)),   # a label colon is not a time colon
    ('12.54 to 17.83', 'a_to_b', (12.54, 17.83), (12.54, 17.83)),
    ('0.54 to 1.20', 'a_to_b', (0.54, 1.20), (0.54, 1.20)),  # m.ss stays seconds (unchanged)
    ('There are none.', 'a_to_b', None, None),
    ('It happens from 3 to 7.', 'free', (3, 7), (3, 7)),
]
POINT = [('The event starts at 00:08.', 8.0), ('at 1:5', None), ('around 12.5 seconds', 12.5), ('00:08 - 00:12', 10.0)]


def fmt_pair(p):
    return 'None' if p is None else f'({p[0]:g}, {p[1]:g})'


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9


fails = 0
print(f"{'raw':62s} {'fmt':10s} {'v1 strict':>14s} {'v2 strict':>14s} {'v1 lenient':>14s} {'v2 lenient':>14s}")
for raw, fmt, es, el in CASES:
    s2, l2 = v2.parse_strict(raw, fmt), v2.parse_lenient(raw)
    s1 = v1.parse_strict(raw, fmt) if v1 else None
    l1 = v1.parse_lenient(raw) if v1 else None
    ok = same(s2, es) and same(l2, el)
    fails += not ok
    print(f"{raw[:62]:62s} {fmt:10s} {fmt_pair(s1):>14s} {fmt_pair(s2):>14s} {fmt_pair(l1):>14s} {fmt_pair(l2):>14s}"
          f"{'' if ok else '   FAIL (expected ' + fmt_pair(es) + ' / ' + fmt_pair(el) + ')'}")
for raw, e in POINT:
    p2 = v2.parse_point(raw)
    ok = (p2 is None and e is None) or (p2 is not None and e is not None and abs(p2 - e) < 1e-9)
    fails += not ok
    print(f"point {raw!r:40s} v1 {v1.parse_point(raw) if v1 else '-'}  v2 {p2}{'' if ok else '  FAIL'}")

# example spans of the registry prompts
P = json.load(open(os.path.join(HERE, 'prompts.json'), encoding='utf-8'))
EXPECT = {'timer1_default': (12.54, 17.83), 'timer1_r1': (12.54, 17.83), 'timer1_r1_nothink': (12.54, 17.83),
          'tz_official': (12.54, 17.83), 'vchat': (12.54, 17.83), 'lmms_eval': (24.3, 30.4)}
for k, v in P.items():
    if k.startswith('_') or not isinstance(v, dict):
        continue
    ex = v2.example_span(v.get('text', ''))
    ok = same(ex, EXPECT.get(k))
    fails += not ok
    print(f'example span {k:20s} {fmt_pair(ex)}{"" if ok else "  FAIL"}')

# echo flag
rows = [{'raw': '12.54 to 17.83', 'video': 'a', 'gs': 12.0, 'ge': 18.0, 'dur': 30},
        {'raw': '12.50 to 17.83', 'video': 'a', 'gs': 12.0, 'ge': 18.0, 'dur': 30},
        {'raw': 'The event happens in 00:08 - 00:12', 'video': 'b', 'gs': 0.0, 'ge': 8.0, 'dur': 30}]
base1 = v1.score_rows(rows, 'a_to_b', 'strict') if v1 else None
base2 = v2.score_rows(rows, 'a_to_b', 'strict')
if base1 is not None:
    ok = [sorted(d) for d in base1] == [sorted(d) for d in base2]
    fails += not ok
    print(f'echo off: v2 per-row keys identical to v1: {ok}')
e = v2.score_rows(rows, 'a_to_b', 'strict', example=(12.54, 17.83))
m = v2.score_rows(rows, 'a_to_b', 'strict', example=(12.54, 17.83), echo_miss=True)
ok = [d['echo'] for d in e] == [True, False, False] and e[0]['iou'] > 0.5 and m[0]['iou'] == 0.0 and not m[0]['pt_hit'] \
    and m[1]['iou'] == e[1]['iou']
fails += not ok
print(f"echo flag: {[d['echo'] for d in e]}, iou flagged {e[0]['iou']:.3f} -> as miss {m[0]['iou']:.3f}: {'ok' if ok else 'FAIL'}")
# the v1 spurious strict hit: '00:08 - 00:12' against GT [0, 8]
if v1:
    a1 = v1.score_rows(rows[2:], 'a_dash_b', 'strict')[0]
    a2 = v2.score_rows(rows[2:], 'a_dash_b', 'strict')[0]
    print(f"'00:08 - 00:12' vs GT [0, 8], strict a_dash_b: v1 iou {a1['iou']:.2f} (spurious), v2 iou {a2['iou']:.2f} parsed {a2['parsed']}")
print('ALL OK' if fails == 0 else f'{fails} FAILURES')
sys.exit(1 if fails else 0)
