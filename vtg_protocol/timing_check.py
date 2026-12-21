"""Clock test with paired, duration-stratified resampling."""
from itertools import combinations
from math import exp, log, inf
from random import Random
from statistics import median
import subprocess
import sys
from .parsers import lenient


def build_videos(source, output, per_length=12, seed=0):
    return subprocess.run([sys.executable, "-m", "vtg_protocol._canary", "--src", str(source),
                           "--out", str(output), "--per-len", str(per_length), "--seed", str(seed)], check=True)


def midpoint_ratio(row):
    p = lenient(row["raw"])
    return sum(p) / (row["gs"] + row["ge"]) if p else 0.0


def r(rows):
    return median(map(midpoint_ratio, rows))


def rho(test, reference):
    return r(test) / r(reference)


def _sample(test, reference, draws=2000, seed=20261001):
    def index(rows):
        out = {}
        for row in rows:
            key = row["qid"], row["dur"], row["gs"], row["ge"]
            if key in out:
                raise ValueError("Duplicate timing record")
            out[key] = midpoint_ratio(row)
        return out
    t, b = index(test), index(reference)
    if t.keys() != b.keys() or not t:
        raise ValueError("Expected matching nonempty timing sets")
    groups = {}
    for key in sorted(t):
        groups.setdefault(key[1], []).append(key)
    samples = {key: [] for key in ["all", *groups]}
    rng = Random(seed)
    for _ in range(draws):
        ids = {d: [rng.choice(groups[d]) for _ in groups[d]] for d in sorted(groups)}
        ids["all"] = sum(ids.values(), [])
        for d, keys in ids.items():
            denominator = median(b[q] for q in keys)
            if denominator > 0:
                samples[d].append(median(t[q] for q in keys) / denominator)
    return samples


def tolerance_band(correct_runs):
    """Maximum 97.5th percentile of absolute log ratios across healthy pairs."""
    limits = []
    for x, y in combinations(correct_runs, 2):
        values = sorted(abs(log(v)) for v in _sample(x, y)["all"] if v > 0)
        if not values:
            raise ValueError("No positive calibration ratios")
        limits.append(values[int(.975 * len(values)) - 1])
    delta = max(limits)
    return exp(-delta), exp(delta)


def decision(test, reference, band):
    """Pooled 95% and duration-specific 98.75% intervals."""
    intervals = {}
    for key, values in _sample(test, reference).items():
        a = .025 if key == "all" else .00625
        values.sort()
        n = len(values)
        intervals[key] = ((0, inf) if n < 20 or (key != "all" and n < 1900)
                          else (values[int(n*a)], values[int(n*(1-a))-1]))
    lo, hi = band
    if any(b < lo or a > hi for a, b in intervals.values()):
        return "incompatible"
    a, b = intervals["all"]
    return "compatible" if a >= lo and b <= hi else "inconclusive"
