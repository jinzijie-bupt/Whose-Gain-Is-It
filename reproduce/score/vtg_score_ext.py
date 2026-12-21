#!/usr/bin/env python3
"""vtg_score_ext.py - SENSITIVITY-ANALYSIS parser extension (parser_audit workstream, 2026-10-01).
NOT the paper's parser. The frozen evaluator is code_v2/vtg_score.py (md5 2141ba47...); this file imports it unchanged.

parse_ext(raw, dur, tier) = the frozen lenient pair if it parses (so no already-parsed answer ever changes);
otherwise one of the extra patterns below, searched in the same answer region as the frozen parser:
 tier 1 (explicit two-time constructions)
   keyval  start[_ time] [=:] X ... end[_ time] [=:] Y      start_time="4.00" end_time="16.00"; "start time": 0, "end time": 15;
                                                            Start Time: 22.9\nEnd Time: 30.9
   verbal  start/begin... X ... end/finish/until/till... Y  starts at 18.0 seconds and ends at 27.0 seconds;
                                                            the start timestamp is X and the end timestamp is Y;
                                                            between the start time of X and the end time of Y
   fromto  from [<=15 non-digit chars] X ... to/until Y      from second 00:04 to second 00:08; from the 00:00 to the 00:17 second
   wrap    <X> - <Y>, [X] to [Y], "X" - "Y"                 The event happens in <00:07> - <00:10> seconds.
   bare    the region holds exactly two times separated by whitespace only   0.00\n5.00 ; ...: 28.0 34.0
 tier 2 (adds one implicit bound; tier 2 includes tier 1)
   first   in/within/during the first X seconds -> (0, X);  in the last X seconds -> (dur - X, dur)
   begin   from the beginning/start ... until/to X -> (0, X);   X ... until/to the end -> (X, dur)
Guard: an output that opens <think> but never closes it and has no answer tag (truncated reasoning) is not read by the
extension. Leftmost match among the patterns of a tier wins. Reversed pairs are left to iou() (it sorts endpoints),
exactly as in the frozen scorer."""
import re
import sys

import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtg_score_v2 as V  # noqa: E402

T = V.TIME
UNIT = r'(?:\s*(?:s|sec|secs|seconds?)\b)?'
KEY_S = '\\bstart(?:[ _-]?(?:time(?:stamp)?|point)|\u65f6\u95f4)?'
KEY_E = '\\bend(?:[ _-]?(?:time(?:stamp)?|point)|\u65f6\u95f4)?'
ASSIGN = r'\s*["\']?\s*[=:]\s*["\']?\s*'
TIER1 = {
    'keyval': re.compile(KEY_S + ASSIGN + T + r'[^\d]{0,40}?' + KEY_E + ASSIGN + T, re.I),
    'verbal': re.compile(r'(?:\b(?:start|begin)\w*\b[^\d]{0,40}?' + T + UNIT + r'|' + T + UNIT + r')'
                         r'[^\d]{0,60}?\b(?:end(?:s|ed|ing)?|finish\w*|conclud\w*|stop\w*|until|till)\b[^\d]{0,30}?' + T, re.I),
    'fromto': re.compile(r'\bfrom\b[^\d]{0,15}?' + T + UNIT + r'[^\d]{0,12}?\b(?:to|until|till|through)\b[^\d]{0,15}?' + T, re.I),
    'wrap': re.compile(r'[<\[("\']\s*' + T + r'\s*[>\])"\']' + UNIT + r'\s*(?:to|-|–|—|and|,|~)\s*[<\[("\']?\s*' + T, re.I),
    'bare': re.compile(r'^[^\d]{0,60}?' + T + UNIT + r'[ \t]*\n?[ \t]*' + T + UNIT + r'[^\d]*$', re.I),
}
TIER2 = {
    'first': re.compile(r'\b(?:in|within|during|for) the (first|last) ' + T + UNIT, re.I),
    'begin': re.compile(r'\bfrom the (?:very )?(?:beginning|start)\b[^\d]{0,40}?\b(?:until|till|to|up to|through)\b[^\d]{0,20}?' + T
                        + r'|' + T + UNIT + r'[^\d]{0,30}?\b(?:until|till|to|through) the (?:very )?end\b', re.I),
}
# the construction named in the appendix ("starts at 12.5 s and ends at 17 s"), counted separately (narrow)
STARTS_ENDS = re.compile(r'\b(?:starts?|begins?|starting|beginning)\b[^\d]{0,30}?\bat\s+(?:approximately |around |about )?' + T + UNIT +
                         r'[^\d]{0,40}?\b(?:ends?|ending|finish(?:es|ing)?)\b[^\d]{0,20}?\bat\s+(?:approximately |around |about )?' + T, re.I)


def truncated_reasoning(raw):
    return bool(re.search(r'<think>', raw, re.I)) and not re.search(r'</think>', raw, re.I) and not re.search(r'<answer', raw, re.I)


def _tier2_pair(name, m, dur):
    g = [x for x in m.groups() if x is not None]
    if name == 'first':
        which, t = m.group(1).lower(), V.to_sec(m.group(2))
        return (0.0, t) if which == 'first' else (max(0.0, dur - t), dur)
    t = V.to_sec(g[0])
    return (0.0, t) if m.group(1) is not None else (t, dur)


def parse_ext(raw, dur=0.0, tier=1):
    """returns (pair or None, source) with source in {'frozen', <pattern name>, None}"""
    p = V.parse_lenient(raw)
    if p is not None:
        return p, 'frozen'
    if truncated_reasoning(raw):
        return None, None
    reg = V.answer_region(raw)
    best = None
    pats = list(TIER1.items()) + (list(TIER2.items()) if tier >= 2 else [])
    for name, rx in pats:
        m = rx.search(reg.strip() if name == 'bare' else reg)
        if not m:
            continue
        pos = m.start()
        if name in TIER2:
            pair = _tier2_pair(name, m, dur)
        else:
            g = [x for x in m.groups() if x is not None]
            pair = (V.to_sec(g[0]), V.to_sec(g[1]))
        # tier-1 patterns win ties against tier-2 patterns at the same or later position
        key = (pos, 0 if name in TIER1 else 1)
        if best is None or key < best[0]:
            best = (key, pair, name)
    if best is None:
        return None, None
    return best[1], best[2]


if __name__ == '__main__':  # self-test
    tests = [
        ('starts at 12.5 s and ends at 17 s', (12.5, 17.0), 'verbal'),
        ('<answer start_time="55.00" end_time="85.00">A woman.</answer>', (55.0, 85.0), 'keyval'),
        ('```json\n[\n\t{"start_time": "0.00", "end_time": "7.22"}\n]\n```', (0.0, 7.22), 'keyval'),
        ('Start Time: 22.9\nEnd Time: 30.9', (22.9, 30.9), 'keyval'),
        ('start time: 10.00\nend time: 15.00', (10.0, 15.0), 'keyval'),
        ('The start timestamp is 19.07 and the end timestamp is 21.07.', (19.07, 21.07), 'verbal'),
        ('occurs between the start time of 26.17 seconds and the end time of 31.70 seconds.', (26.17, 31.7), 'verbal'),
        ('The person starts sneezing at 25.00 seconds and continues until 27.00 seconds.', (25.0, 27.0), 'verbal'),
        ('The lightbulb lights up at 22.00 seconds and stays lit until 23.00 seconds.', (22.0, 23.0), 'verbal'),
        ('The event happens in <00:07> - <00:10> seconds.', (7.0, 10.0), 'wrap'),
        ('0.00\n5.00', (0.0, 5.0), 'bare'),
        ('start time to end time: 28.0 34.0\n</answer>', (28.0, 34.0), 'bare'),
        ('The described content occurs at 29.07 seconds.', None, None),
        ('There are none.', None, None),
        ('<think>\nthe person in the first 12.54 seconds', None, None),
        ('12.54 to 17.83', (12.54, 17.83), 'frozen'),
        ('The described content occurs from second 00:04 to second 00:08.', (4.0, 8.0), 'fromto'),
        ('putting food into the refrigerator from the 00:00 to the 00:17 second.', (0.0, 17.0), 'fromto'),
        ('<answer start\u65f6\u95f4="103.92" end\u65f6\u95f4="108.21">Animation of the number 7</answer>', (103.92, 108.21), 'keyval'),
    ]
    ok = True
    for s, want, src in tests:
        got, g_src = parse_ext(s, 30.0, 1)
        flag = (got == want and g_src == src)
        ok &= flag
        print('OK ' if flag else 'BAD', repr(s[:60]), got, g_src)
    for s, want in [('The described content occurs in the first 20 seconds of the video.', (0.0, 20.0)),
                    ('working on a laptop from the beginning of the video until around 24.5 seconds.', (0.0, 24.5)),
                    ('occurs in the last 5 seconds', (25.0, 30.0)), ('from 12 seconds until the end', (12.0, 30.0))]:
        got, g_src = parse_ext(s, 30.0, 2)
        flag = got == want
        ok &= flag
        print('OK ' if flag else 'BAD', 'tier2', repr(s[:60]), got, g_src)
    print('ALL OK' if ok else 'SOME FAILED')
