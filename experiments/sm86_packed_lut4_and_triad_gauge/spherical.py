"""W80 and residual VQ reference routines from SiliForge."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sphere as sm
from sphere import numeric, require, G
# W80 directions are all nonzero ternary vectors divided by their lengths.
# For fixed support size k, align signs and take the k largest magnitudes.
# Maximising the four prefix sums divided by sqrt(k) is equivalent to
# exhaustive search over all 80 directions for the inner product objective.
_POWERS = 3**np.arange(4)
_TERNARY = np.delete(np.arange(81), 40)[:, None] // _POWERS % 3 - 1
W80 = _TERNARY/np.linalg.norm(_TERNARY, axis=1, keepdims=True)
W80.flags.writeable = False
_RADII = np.array([.83, 1.72, 2.68])
_RESIDUAL = (np.array([0.]), np.array([-.255, .255]),
             np.array([-.492, -.151, .151, .492]))


def w80_direction(v):
    """Return direction indices, favouring small supports and low coordinates."""
    v = numeric(v)
    require(v.shape[-1:] == (4,), 'expected four coordinates')
    order = np.argsort(-np.abs(v), axis=-1, kind='stable')
    mags = np.take_along_axis(np.abs(v), order, axis=-1)
    scores = np.cumsum(mags, axis=-1)/np.sqrt(np.arange(1, 5))
    cut = scores.argmax(axis=-1, keepdims=True)
    active = np.argsort(order, axis=-1) <= cut
    ternary = np.where(active, np.where(v < 0, -1, 1), 0)
    raw = np.sum((ternary+1)*_POWERS, axis=-1)
    return raw-(raw > 40)


def _w80_fit(groups, bits, signs):
    # Signed Walsh rotation spreads isolated spikes within each group.
    v = ((groups*signs) @ sm.H).reshape(-1, G//4, 4)
    direction = w80_direction(v)
    unit = W80[direction]
    projection = np.sum(v*unit, axis=-1)
    rms = np.sqrt(np.mean(groups*groups, axis=1))
    levels = _RESIDUAL[bits-2]
    meta = sm.gain_code(rms, 9)
    for step in range(3):
        scale = np.maximum(sm.gain(meta, 9), 1.e-30)[:, None]
        shell = np.searchsorted((_RADII[1:]+_RADII[:-1])*.5, projection/scale)
        c = unit*_RADII[shell, None]
        residual = v/scale[..., None]-c
        digits = np.searchsorted((levels[1:]+levels[:-1])*.5, residual)
        c += levels[digits]
        if step < 2:
            optimum = np.sum(v*c, axis=(1, 2))/np.sum(c*c, axis=(1, 2))
            meta = sm.gain_code(np.maximum(0, optimum), 9)
    # One byte codes 80 directions × 3 shells. Remaining bits are
    # low-first residual digits, one per coordinate.
    code = (direction+80*shell).astype('u1')
    if bits == 3:
        tail = np.packbits(digits.reshape(-1, G), axis=1, bitorder='little')
        code = np.column_stack((code, tail))
    elif bits == 4:
        code = np.column_stack((code, sm.pack(digits.reshape(-1, G), 2)))
    return meta, code


def _w80_read(code, bits):
    base, tail = code[:, :16], code[:, 16:]
    require(np.all(base < 240), 'reserved spherical direction')
    c = W80[base % 80]*_RADII[base // 80, None]
    c = c.reshape(-1, G)
    if bits == 3:
        c += _RESIDUAL[1][np.unpackbits(tail, axis=1, bitorder='little')]
    elif bits == 4:
        c += _RESIDUAL[2][sm.unpack(tail, 2)]
    return c


def _nearest(x, table):
    cost = ((x[:, 0, None]-table[:, 0])**2 + (x[:, 1, None]-table[:, 1])**2)
    return cost.argmin(axis=1)


def _dictionary(w, bits, d):
    """Deterministic residual K-means on evenly spaced complete groups."""
    n, k = w.shape
    groups = n*k//G
    idx = np.linspace(0, groups-1, min(512, groups), dtype=np.int64)
    r, col = divmod(idx, k//G)
    c = col[:, None]*G+np.arange(G)
    x = w[r[:, None], c]/d[c]
    scale = np.sqrt(np.mean(x*x, axis=1))
    x = (x/np.maximum(scale[:, None], 1.e-30)).reshape(-1, 2)
    table = np.zeros((2, 1 << bits, 2), dtype='<f4')
    for centers in table:
        # Fix code zero, so a residual stage can always abstain.
        error = np.sum(x*x, axis=1)
        for j in range(1, len(centers)):
            centers[j] = x[error.argmax()]
            error = np.minimum(error, np.sum((x-centers[j])**2, axis=1))
        for _ in range(6):
            labels = _nearest(x, centers)
            for j in range(1, len(centers)):
                subset = x[labels == j]
                if len(subset):
                    centers[j] = subset.mean(axis=0)
        x = x-centers[_nearest(x, centers)]
    return table


def _rvq_fit(groups, bits, table):
    scale = np.sqrt(np.mean(groups*groups, axis=1))
    meta = sm.gain_code(scale, 9)
    x = (groups/np.maximum(sm.gain(meta, 9)[:, None], 1.e-30)).reshape(-1, 2)
    ids = []
    for centers in table:
        i = _nearest(x, centers)
        ids.append(i)
        x -= centers[i]
    return meta, sm.pack(np.column_stack(ids).reshape(-1, G), bits)

def _read(meta, code, route_id, bits, signs, table):
    scales = sm.gain(meta, 9)
    if route_id == 'W80':
        c = (_w80_read(code, bits) @ sm.H)*signs
    else:
        digits = sm.unpack(code, bits).reshape(-1, 2)
        c = (table[0, digits[:, 0]].astype(float)+table[1, digits[:, 1]]).reshape(-1, G)
    return c*scales[:, None]
