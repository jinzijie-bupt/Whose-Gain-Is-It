"""Public parser port for timelens."""
import re

NAME = 'timelens'
NATIVE_GE = True


def extract_time(paragraph):
    paragraph = paragraph.lower()

    timestamps = []

    time_regex = re.compile(
        r"\b(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?|\d{1,2}:\d{2}(?:\.\d+)?)\b"
    )
    time_matches = re.findall(time_regex, paragraph)
    time_matches = time_matches[: len(time_matches) // 2 * 2]

    if time_matches:
        time_matches_converted = []
        for t in time_matches:
            parts = t.split(":")
            if len(parts) == 3:  # HH:MM:SS.xx format
                h, m = map(int, parts[:2])
                s = float(parts[2])
                time_in_sec = h * 3600 + m * 60 + s
            elif len(parts) == 2:  # MM:SS.xxx format
                m = int(parts[0])
                s = float(parts[1])
                time_in_sec = m * 60 + s
            time_matches_converted.append(float(time_in_sec))
        timestamps = [
            (time_matches_converted[i], time_matches_converted[i + 1])
            for i in range(0, len(time_matches_converted), 2)
        ]

    if len(timestamps) == 0:
        patterns = [
            r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)",  # 18.5 - 23.0
            r"(\d+\.?\d*)\s+to\s+(\d+\.?\d*)",  # 18.5 to 23.0
        ]
        for time_pattern in patterns:
            time_matches = re.findall(time_pattern, paragraph)
            if time_matches:
                timestamps = [(float(start), float(end)) for start, end in time_matches]
                break

    if len(timestamps) == 0:
        time_regex = re.compile(r"\b(\d+\.\d+|\d+)\b")  # time formats (e.g., 18, 18.5)
        time_matches = re.findall(time_regex, paragraph)
        time_matches = time_matches[: len(time_matches) // 2 * 2]
        timestamps = [
            (float(time_matches[i]), float(time_matches[i + 1]))
            for i in range(0, len(time_matches), 2)
        ]

    timestamps = [(start, end) for start, end in timestamps]
    return timestamps


def parse(raw, row=None):
    ts = extract_time(raw)
    if len(ts) == 0:
        return None
    return [ts[0]]


def native_iou(pred, gs, ge, dur):
    if pred is None:
        pred = [[dur + 10, dur + 20]]
    start, end = pred[0]
    b = (round(start / 1.0) * 1.0, round(end / 1.0) * 1.0)
    a = (gs, ge)
    max0 = max((a[0]), (b[0]))
    min0 = min((a[0]), (b[0]))
    max1 = max((a[1]), (b[1]))
    min1 = min((a[1]), (b[1]))
    den = max1 - min0
    return max(min1 - max0, 0) / den if den != 0 else 0.0
