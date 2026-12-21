"""Public parser port for videochat_r1."""
import ast
import numbers
import re

NAME = 'videochat_r1'
NATIVE_GE = True


def _windows(obj):
    try:
        items = list(obj)
    except TypeError:
        return None
    out = []
    for it in items:
        if isinstance(it, (str, bytes, dict)):
            return None
        try:
            pair = list(it)
        except TypeError:
            return None
        if len(pair) != 2 or not all(isinstance(x, numbers.Real) and not isinstance(x, bool) for x in pair):
            return None
        out.append((float(pair[0]), float(pair[1])))
    return out or None


def parse(raw, row=None):
    match_glue = re.search(r'<answer>(.*?)</answer>', raw, re.DOTALL)
    try:
        pred_glue = ast.literal_eval(match_glue.group(1) if match_glue else raw)
    except Exception:
        return None
    if isinstance(pred_glue, (str, bytes, dict, numbers.Number)):
        return None
    return _windows(pred_glue)


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = [list(i) for i in intervals]
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0][:]]
    for current in sorted_intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1]:
            merged[-1][1] = max(last[1], current[1])
        else:
            merged.append(current[:])
    return merged


def compute_iou(list_a, list_b):
    merged_a = merge_intervals(list_a)
    merged_b = merge_intervals(list_b)
    len_a = sum(end - start for start, end in merged_a)
    len_b = sum(end - start for start, end in merged_b)
    intersection = 0
    i = j = 0
    while i < len(merged_a) and j < len(merged_b):
        a_start, a_end = merged_a[i]
        b_start, b_end = merged_b[j]
        start = max(a_start, b_start)
        end = min(a_end, b_end)
        if start < end:
            intersection += end - start
        if a_end < b_end:
            i += 1
        else:
            j += 1
    union = len_a + len_b - intersection
    if union == 0:
        return 1.0
    return intersection / union


def native_iou(pred, gs, ge, dur):
    if pred is None:
        return 0.0
    return compute_iou(pred, [(gs, ge)])
