import re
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


