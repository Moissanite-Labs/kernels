from bisect import bisect_left, bisect_right
import math


def integrate(samples, a, b, n):
    stamps = [r[0] for r in samples]
    i, j = bisect_right(stamps, a) - 1, bisect_left(stamps, b)
    if i < 0 or j >= len(stamps) or j - i < 4 or n < 1:
        raise ValueError("incomplete sample window")
    interval = samples[i : j + 1]
    joules = 0.0
    gaps = []
    for left, right in zip(interval, interval[1:]):
        t, u = left[0], right[0]
        l, r = max(t, a), min(u, b)
        gaps.append(u - t)
        joules += (r - l) * (
            left[1] + (right[1] - left[1]) * ((l + r) * 0.5 - t) / (u - t)
        )
    # Mean polling frequency across the bracketing samples. Track shorter
    # segments as well, with at least 32 gaps per segment when available.
    chunks = max(1, len(gaps) // 32)
    edges = [len(gaps) * k // chunks for k in range(chunks + 1)]
    rates = [
        (y - x) / (interval[y][0] - interval[x][0]) for x, y in zip(edges, edges[1:])
    ]
    if min(gaps) <= 0 or not math.isfinite(joules) or joules <= 0:
        raise ValueError("invalid power trace")
    return dict(
        start=a,
        end=b,
        tokens=n,
        tps=n / (b - a),
        nvml_avg_power_w=joules / (b - a),
        energy_j_per_tok=joules / n,
        energy_tok_per_j=n / joules,
        energy_wh_run=joules / 3600,
        sample_count=len(interval),
        min_hz=min(rates),
        max_hz=max(rates),
        measured_hz=(j - i) / (stamps[j] - stamps[i]),
        max_gap_ms=1000 * max(gaps),
        peak_mib=max(q[5] for q in interval),
    )


def aggregate(rows):
    seconds = sum(w["end"] - w["start"] for w in rows)
    joules = sum(w["energy_wh_run"] for w in rows) * 3600
    count = sum(w["tokens"] for w in rows)
    return dict(
        windows=len(rows),
        sample_count=sum(w["sample_count"] for w in rows),
        min_hz=min(w["min_hz"] for w in rows),
        max_hz=max(w["max_hz"] for w in rows),
        max_gap_ms=max(w["max_gap_ms"] for w in rows),
        nvml_avg_power_w=joules / seconds,
        energy_j_per_tok=joules / count,
        energy_tok_per_j=count / joules,
        energy_wh_run=joules / 3600,
        tokens=count,
        seconds=seconds,
    )


def session_metrics(samples, a, b):
    """Report whole-session energy without attributing calibration to decode tokens."""
    row = integrate(samples, a, b, 1)
    for key in ("tokens", "tps", "energy_j_per_tok", "energy_tok_per_j"):
        del row[key]
    return row
