"""Public parser port for timezero."""
import re

NAME = 'timezero'
NATIVE_GE = True


def parse_timestamp_output(output_string):
    matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", output_string)
    if not matches:
        answer_match = re.search(r"<answer>(.*?)</answer>", output_string)
        if answer_match:
            answer_content = answer_match.group(1).strip()
            answer_matches = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", answer_content)
            if answer_matches:
                last_match = answer_matches[-1]
                return float(last_match[0]), float(last_match[2])
        return None, None

    last_match = matches[-1]
    start_time_str = last_match[0]
    end_time_str = last_match[2]

    try:
        start_time = float(start_time_str)
        end_time = float(end_time_str)
        return start_time, end_time
    except ValueError:
        return None, None


def parse(raw, row=None):
    sp, ep = parse_timestamp_output(raw)
    if sp is None or ep is None:
        return None
    return [(sp, ep)]


def native_iou(pred, gs, ge, dur):
    if pred is None:
        return 0.0
    sp, ep = pred[0]
    s, e = gs, ge
    den = max(e, ep) - min(s, sp)
    if den == 0:
        return 0.0
    return max((min(e, ep) - max(s, sp)) / den, 0)
