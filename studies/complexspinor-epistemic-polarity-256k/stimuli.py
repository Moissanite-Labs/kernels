"""Deterministic sampling shared by the GPU runner and offline input checks."""
import hashlib
import random

import numpy as np


def pin(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.tobytes()).hexdigest()


def wiki(seed, t, plan, sizes, corpora=None):
    rng = random.Random(1000 * seed + t)
    fingerprints, rows = {}, {}
    counts = dict(train=plan['wiki_steps'] * plan['tokens_per_step'] // t, validation=32, test=64)
    for split, n in counts.items():
        starts = [rng.randrange(sizes[split] - t) for _ in range(n)]
        fingerprints[split] = pin(np.asarray(starts, dtype='<i8'))
        if corpora is not None:
            raw = corpora[split]
            buf = bytearray().join(raw[s:s+t+1] for s in starts)
            rows[split] = np.frombuffer(buf, dtype=np.uint8).reshape(n, t+1)
    return fingerprints, rows


def phase_grid(t):
    a = np.repeat(np.arange(32), 8)
    s = np.tile(np.arange(1, 16, 2), 32)
    return ((a[:, None] + s[:, None] * np.arange(t+1)) % 32).astype('u1')


def records(rng, n, t, d=None):
    """For tests item zero is the queried record. All keys are exchangeable."""
    x = rng.integers(128, 256, size=(n, t), dtype='u1')
    keys = (32 + rng.random((n, 16)).argsort(1)[:, :8]).astype('u1')
    values = rng.integers(64, 128, size=(n, 8), dtype='u1')
    i = np.arange(n)[:, None]
    if d is None:
        loc = 2 * rng.random((n, (t-8)//2)).argsort(1)[:, :8]
        order = rng.random((n, 8)).argsort(1)
        x[:, -8:] = keys[i, order]
        labels = values[i, order]
    else:
        target = t - 2 - d
        choices = np.arange(0, t-2, 2)
        choices = choices[choices != target]
        loc = np.empty((n, 8), dtype=int)
        loc[:, 0] = target
        loc[:, 1:] = np.stack([rng.choice(choices, 7, replace=False) for _ in range(n)])
        x[:, -1] = keys[:, 0]
        labels = values[:, 0]
    x[i, loc] = keys
    x[i, loc+1] = values
    if d is None:
        return x, labels
    clone = x.copy()
    changed = 64 + ((labels.astype(int) - 64 + rng.integers(1, 64, n)) % 64)
    clone[:, target+1] = changed
    return np.vstack((x, clone)), np.concatenate((labels, changed.astype('u1')))


def joint(seed, steps):
    n = steps * 32
    rng = np.random.default_rng(seed + 10000)
    a = rng.integers(32, size=(n, 1))
    s = 1 + 2 * rng.integers(8, size=(n, 1))
    osc = ((a + s * np.arange(129)) % 32).astype('u1')
    x, y = records(np.random.default_rng(seed + 20000), n, 128)
    return dict(phase=osc, needle=x, answers=y)


def probes(seed, lengths):
    for t in lengths:
        for d in (64, t//2, t-96):
            x, y = records(np.random.default_rng(100000*seed + 10*t + d), 64, t, d)
            yield t, d, x, y
