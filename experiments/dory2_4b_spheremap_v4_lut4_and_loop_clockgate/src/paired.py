"""Paired differences outside the control prefix, with contiguous resampling blocks."""

import numpy as np


def compare(baseline, candidate):
    base, alt = map(lambda rows: np.asarray(rows[32:], dtype=np.float64), (baseline, candidate))
    if base.shape != (558, 4) or not np.array_equal(base[:, 0], alt[:, 0]):
        raise ValueError("Unexpected evaluation pairs")

    def metrics(x):
        n = x[..., 0]
        return np.stack([np.exp(x[..., 1] / n), x[..., 2] / n, x[..., 3] * 100 / n], axis=-1)

    def pool(x):
        return metrics(x.sum(axis=0))

    rng = np.random.default_rng(20261227)

    # Six adjacent windows per block, with the short final window retained.
    def block(x):
        return x.reshape(93, 6, 4).sum(axis=1)

    pairs = rng.integers(0, 93, size=(4096, 93))

    def resample(x):
        return metrics(block(x)[pairs].sum(axis=1))

    d = resample(alt) - resample(base)
    return dict(
        start_window_zero_based=32,
        windows=558,
        targets=int(base[:, 0].sum()),
        metric_order=["ppl", "kl", "top1_pct"],
        v3=pool(base).tolist(),
        v4=pool(alt).tolist(),
        delta=(pool(alt) - pool(base)).tolist(),
        seed=20261227,
        resamples=4096,
        block_windows=6,
        descriptive_percentiles=[2.5, 97.5],
        limits=np.percentile(d, [2.5, 97.5], axis=0).tolist(),
    )
