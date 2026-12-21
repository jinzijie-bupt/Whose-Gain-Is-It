"""Public parser port for lmms_eval."""
import re

NAME = 'lmms_eval'
NATIVE_GE = True  # R@t counts IoU >= t


def _time_to_seconds(timestamp):
    parts = timestamp.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = map(float, parts)
        return hours * 3600 + minutes * 60 + seconds
    minutes, seconds = map(float, parts)
    return minutes * 60 + seconds


def extract_time(paragraph):
    prompt = "A specific example is : 20.8 - 30.0 seconds".lower()
    paragraph = paragraph.lower().replace(prompt, "").replace("to", "-")
    sentences = re.split(r"[!?\n]", paragraph)

    keywords = ["starts", "ends", "happens in", "start time", "end time", "start", "end", "happen"]
    candidates = [sentence for sentence in sentences if any(keyword in sentence for keyword in keywords)]
    if not candidates:
        candidates = sentences

    timestamps = []
    time_format_range_pattern = re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\s*[–-]\s*(\d{1,2}:\d{2}(?::\d{2})?)\b")
    main_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)")
    time_number_pattern = re.compile(r"\b(\d+(?:\.\d+)?)\b")
    time_format_pattern = re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b")
    fallback_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*s?\s*[–-]\s*(\d+(?:\.\d+)?)\s*s?")

    for sentence in candidates:
        time_matches = time_format_range_pattern.findall(sentence)
        if time_matches:
            timestamps = [[_time_to_seconds(start), _time_to_seconds(end)] for start, end in time_matches]
            break

    if not timestamps:
        for sentence in candidates:
            time_matches = main_pattern.findall(sentence)
            if time_matches:
                timestamps = [[float(start), float(end)] for start, end in time_matches]
                break

    if not timestamps:
        times = []
        for sentence in candidates:
            time = time_format_pattern.findall(sentence)
            if not time:
                continue
            times.extend(_time_to_seconds(timestamp) for timestamp in time)
        times = times[: len(times) // 2 * 2]
        timestamps = [(times[i], times[i + 1]) for i in range(0, len(times), 2)]

    if not timestamps:
        times = []
        for sentence in candidates:
            time = time_number_pattern.findall(sentence)
            if time:
                times.append(float(time[0]))
        times = times[: len(times) // 2 * 2]
        timestamps = [(times[i], times[i + 1]) for i in range(0, len(times), 2)]

    if not timestamps:
        for sentence in candidates:
            fallback_matches = fallback_pattern.findall(sentence)
            if fallback_matches:
                timestamps = [[float(start), float(end)] for start, end in fallback_matches]
                break

    results = []
    for start, end in timestamps[:1]:
        results.append([start, end] if end > start else [end, start])
    return results


def parse(raw, row=None):
    """-> list of (start, end) windows, or None when lmms-eval counts the answer as a bad prediction."""
    try:
        pred = extract_time(raw)
    except Exception:  # their compute_metrics catches every exception and scores 0
        return None
    if len(pred) != 1:
        return None
    return [(float(pred[0][0]), float(pred[0][1]))]


def native_iou(pred, gs, ge, dur):
    """utils.py L155-161 on the unclipped GT and prediction; failures score 0 (L181-183)."""
    if pred is None:
        return 0.0
    a, b = (gs, ge), pred[0]
    max0 = max(a[0], b[0])
    min0 = min(a[0], b[0])
    max1 = max(a[1], b[1])
    min1 = min(a[1], b[1])
    denom = max1 - min0
    return 0.0 if denom <= 0 else max(min1 - max0, 0) / denom
