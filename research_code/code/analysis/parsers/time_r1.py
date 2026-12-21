"""Public parser port for time_r1."""
import re

NAME = 'time_r1'
NATIVE_GE = False  # R@t counts IoU > t


def extract_answer(output_string):
    matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", output_string)
    if not matches:
        answer_match = re.search(r"<answer>(.*?)</answer>", output_string)
        if answer_match:
            answer_content = answer_match.group(1).strip()
            answer_matches = re.findall(
                r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", answer_content
            )
            if answer_matches:
                last_match = answer_matches[-1]
                return [float(last_match[0]), float(last_match[2])]
        return [None, None]

    last_match = matches[-1]
    start_time_str = last_match[0]
    end_time_str = last_match[2]

    try:
        start_time = float(start_time_str)
        end_time = float(end_time_str)
        return [start_time, end_time]
    except ValueError:
        return [None, None]


def parse(raw, row=None):
    p = extract_answer(raw)
    if None in p:
        return None
    return [(p[0], p[1])]


def native_iou(pred, gs, ge, dur):
    if pred is None:
        return 0.0
    ps, pe = pred[0]
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(0.0, max(pe, ge) - min(ps, gs))
    return inter / union if union > 0 else 0.0
