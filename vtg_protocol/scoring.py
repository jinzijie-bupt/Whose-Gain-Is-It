"""Scores are percentages. Bootstrap intervals are in percentage points."""
from collections import defaultdict
from random import Random
from .parsers import strict, lenient, extended


def iou(span, truth):
    if span is None:
        return 0.0
    a, b = sorted(span)
    c, d = truth
    union = max(b, d) - min(a, c)
    return max(0, min(b, d) - max(a, c)) / union if union > 0 else 0.0


def score(row, parser="extended", fmt="a_to_b"):
    duration = float(row["dur"] or 0)
    end = row["ge"]
    raw = row["raw"]
    p = {"strict": lambda: strict(raw, fmt), "lenient": lambda: lenient(raw),
         "extended": lambda: extended(raw, duration)}[parser]()
    if duration > 0:
        end = min(duration, end)
        if p:
            p = [max(0, min(t, duration)) for t in p]
    return iou(p, (row["gs"], end))


def recall_at_k(predictions, truths, k=1, threshold=0.5):
    """One ranked list of spans and one annotated span per query."""
    if k < 1:
        raise ValueError("k must be positive")
    hits = [any(iou(p, g) >= threshold for p in spans[:k] if p is not None)
            for spans, g in zip(predictions, truths, strict=True)]
    return 100 * sum(hits) / len(hits)


def paired_bootstrap(method, base, parser="extended", threshold=0.5, draws=2000, seed=0):
    """Use stored IoUs. Return gain, lower and upper 95% limits."""
    groups = defaultdict(lambda: [0, 0])
    seen = set()
    for x, y in zip(method, base, strict=True):
        key = x["qid"], x["video"]
        if key != (y["qid"], y["video"]) or key in seen:
            raise ValueError("Unpaired or duplicate query")
        seen.add(key)
        g = groups[x["video"]]
        g[0] += (x["iou"][parser] >= threshold) - (y["iou"][parser] >= threshold)
        g[1] += 1
    if not groups or draws < 1:
        raise ValueError("Empty sample")
    videos = [groups[v] for v in sorted(groups)]
    rng = Random(seed)

    def estimate(sample):
        diffs, sizes = zip(*sample)
        return 100 * sum(diffs) / sum(sizes)

    reps = sorted(estimate(rng.choice(videos) for _ in videos) for _ in range(draws))
    return estimate(videos), reps[draws // 40], reps[-1 - draws // 40]
