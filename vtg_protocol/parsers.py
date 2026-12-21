"""Parse raw answers before clipping to duration."""
import re
from importlib import import_module
from . import _patterns as V

T = V.TIME
UNIT = r'(?:\s*(?:s|sec|secs|seconds?)\b)?'
KEY_S = r'\bstart(?:[ _-]?(?:time(?:stamp)?|point)|\u65f6\u95f4)?'
KEY_E = r'\bend(?:[ _-]?(?:time(?:stamp)?|point)|\u65f6\u95f4)?'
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


def span(raw,fmt,d):
    # Four additional strict formats concern released prompts only. No paper strict
    # comparison uses these supplemental rules.
    if fmt in V.STRICT or fmt=='free':return V.parse_strict(raw,fmt)
    if fmt=='a_to_b_s':
        m=re.search(r'(\d+(?:\.\d+)?)\s*s?\s*to\s*(\d+(?:\.\d+)?)\s*s?',V.answer_region(raw),re.I)
        return tuple(map(float,m.groups())) if m else None
    pat={'time_tag':r'<time>\s*\[\s*@\s*,\s*@\s*\]\s*</time>',
         'boxed_bracket':r'\\boxed\{\s*\[\s*@\s*,\s*@\s*\]\s*\}',
         'json_time':r'"(?:time|timestamp)"\s*:\s*\[\s*@\s*,\s*@\s*\]'}[fmt]
    m=re.search(pat.replace('@',r'(\d+(?:\.\d+)?)'),raw,re.I)
    return tuple(map(float,m.groups())) if m else None


def strict(raw, fmt="a_to_b"):
    return span(raw, fmt, None)


def lenient(raw):
    """Original parser used for timing."""
    return V.parse_lenient(raw)


def extended(raw, duration=0):
    """Tier 1, used for the paper's lenient R@0.5."""
    return parse_ext(raw, duration, 1)[0]


EXTERNAL = ("timezero", "time_r1", "videochat_r1", "timelens", "lmms_eval")


def external(name, raw, row=None):
    if name not in EXTERNAL:
        raise ValueError(name)
    return import_module("._external." + name, __package__).parse(raw, row)
