"""Parsers that turn free-form model responses into evaluable predictions."""
import json
import re
from typing import List, Optional, Tuple



_NUM = r"\d+(?:\.\d+)?"


def _strip_code_fence(text: str) -> str:
    return re.sub(r"```(?:json)?\s*(.*?)\s*```", r"\1", text.strip(), flags=re.DOTALL)


def _to_seconds(v) -> Optional[float]:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(_NUM, v)
        return float(m.group(0)) if m else None
    return None


def parse_windows(response: str) -> List[List[float]]:
    """Extract ``[[start, end], ...]`` (seconds) from a VTG / refinement response.

    Accepts the JSON format requested by the prompt, dict-style windows, bare number pairs
    and phrasings such as ``"from 3.2 to 8.5 seconds"``. Zero-length windows (``end == start``, which the
    models emit for single-second moments) are kept, as in the paper's evaluation, and later widened to the
    minimum window duration; windows with ``end < start`` are dropped.
    """
    text = _strip_code_fence(response or "")
    windows: List[List[float]] = []
    try:
        obj = json.loads(text)
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            obj = obj[0]
        raw = obj.get("relevant_windows", []) if isinstance(obj, dict) else obj
        if not isinstance(raw, list):
            raw = [raw]
        flat: List[float] = []
        for w in raw:
            if isinstance(w, dict):
                s, e = _to_seconds(w.get("start_time", w.get("start"))), _to_seconds(w.get("end_time", w.get("end")))
                if s is not None and e is not None:
                    windows.append([s, e])
            elif isinstance(w, (list, tuple)) and len(w) == 2:
                s, e = _to_seconds(w[0]), _to_seconds(w[1])
                if s is not None and e is not None:
                    windows.append([s, e])
            else:
                v = _to_seconds(w)
                if v is not None:
                    flat.append(v)
        windows += [[flat[i], flat[i + 1]] for i in range(0, len(flat) - 1, 2)]
    except (json.JSONDecodeError, AttributeError, TypeError):
        seg = text
        m = re.search(r"relevant_windows\"?\s*[:=]?\s*(.*)", text, re.IGNORECASE | re.DOTALL)
        if m:
            seg = m.group(1)
        pairs = re.findall(rf"\[\s*({_NUM})\s*(?:seconds?)?\s*,\s*({_NUM})\s*(?:seconds?)?\s*\]", seg)
        if not pairs:
            pairs = re.findall(rf"(?:from\s+)?({_NUM})\s*(?:s|sec|seconds)?\s*(?:to|-|–)\s*({_NUM})", seg, re.IGNORECASE)
        windows = [[float(a), float(b)] for a, b in pairs]
    return [[s, e] for s, e in windows if e >= s]

def ensure_min_duration(windows, min_duration: float):
    out = []
    for s, e in windows:
        if e - s < min_duration:
            ext = min_duration - (e - s)
            s_ext = min(ext / 2, s)
            s, e = s - s_ext, e + (ext - s_ext)
        out.append([round(s, 2), round(e, 2)])
    return out

def iou(a, b) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0

def clean_windows(windows) -> List[List[float]]:
    out = []
    for w in windows or []:
        if isinstance(w, (list, tuple)) and len(w) == 2:
            try:
                s, e = float(w[0]), float(w[1])
            except (TypeError, ValueError):
                continue
            if e > s:
                out.append([s, e])
    return out

def score(rows):
    out = {}
    for mode in ('tempura_max', 'tempura_first', 'timelens_rule'):
        ious, empty = [], 0
        for r in rows:
            gw = [[float(r['gs']), float(r['ge'])]]
            if mode == 'timelens_rule':
                w = parse_windows(r['raw'])
                pw = [] if (not w or w[0][1] <= w[0][0]) else w[:1]
            else:
                pw = clean_windows(ensure_min_duration(parse_windows(r['raw']), 4.0))
                if mode == 'tempura_first':
                    pw = pw[:1]
            if not pw:
                empty += 1; ious.append(0.0); continue
            ious.append(max(iou(c, g) for c in pw for g in gw))
        n = len(rows)
        out[mode] = {'R@0.5': sum(i >= .5 for i in ious) / n, 'R@0.3': sum(i >= .3 for i in ious) / n,
                     'R@0.7': sum(i >= .7 for i in ious) / n, 'mIoU': sum(ious) / n, 'empty': empty / n,
                     'multiwin': sum(len(parse_windows(r['raw'])) > 1 for r in rows) / n}
    return out


