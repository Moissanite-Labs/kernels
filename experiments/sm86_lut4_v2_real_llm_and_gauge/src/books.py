from functools import lru_cache
import numpy as np

G = 64
DEFAULT_SEED = 20261227
POS = {
    2: [.45278003, 1.51041761],
    3: [.24509418, .75600528, 1.34390928, 2.15194570],
    4: [.12841796875, .387939453125, .65673828125, .9423828125,
        1.255859375, 1.6181640625, 2.068359375, 2.732421875],
    5: [.06588966, .19805183, .33137831, .46669952, .60493362, .74713570,
        .89456512, 1.04878332, 1.21180438, 1.38634034, 1.57622808,
        1.78723322, 2.02872840, 2.31773940, 2.69111958, 3.26073249],
}
RINGS = {
    2: ([6, 10], [.7462182, 1.81796619]),
    3: ([4, 10, 15, 18, 17], [.29244301, .73213829, 1.22113134, 1.79710536, 2.58170160]),
    4: ([6, 13, 19, 25, 30, 33, 35, 36, 33, 26],
        [.20126356, .44618931, .68848744, .93723791, 1.19902336,
         1.47959842, 1.78969132, 2.14976136, 2.59785674, 3.23899265]),
}
H = np.ones((1, 1))
for _ in range(6):
    H = np.kron(H, [[1., 1.], [1., -1.]])
H /= 8
H.flags.writeable = False


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def numeric(a):
    a = np.asarray(a)
    require(a.dtype.kind in 'fiu' and a.size > 0, "expected real numeric data")
    a = np.asarray(a, dtype=np.float64)
    require(np.isfinite(a).all(), "non-finite input")
    return a


def signs(width, seed=DEFAULT_SEED):
    require(width > 0 and width % G == 0 and 0 <= seed < 2**32, "sign parameters")
    u = np.random.RandomState(seed).randint(0, 2**32, width, dtype=np.uint32)
    return (2.0 * (u & 1) - 1).reshape(-1, G)


@lru_cache(None)
def levels(b):
    a = np.array(POS[b])
    lut = np.r_[-a[::-1], a]
    lut.flags.writeable = False
    return lut


def gyroid_phase(i):
    x, y, z = np.pi * (np.array([1., 3., 5.]) * i + .5) / 8
    g = np.sin(x)*np.cos(y) + np.sin(y)*np.cos(z) + np.sin(z)*np.cos(x)
    return .5 if g < 0 else 0.


@lru_cache(None)
def panels(b):
    """Code id increases first with sector, then shell."""
    counts, radii = RINGS[b]
    table = []
    for j, (n, r) in enumerate(zip(counts, radii)):
        t = (np.arange(n) + gyroid_phase(j)) * (2*np.pi / n)
        table.append(r * np.stack((np.cos(t), np.sin(t)), axis=1))
    out = np.concatenate(table)
    out.flags.writeable = False
    return out
NF4 = np.array([-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
 -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
 .07958029955625534, .16093020141124725, .24611230194568634,
 .33791524171829224, .44070982933044434, .5626170039176941, .7229568362236023, 1.])
def gain_code(a, f):
    """Positive E5Mf, nearest with ties up and saturation."""
    a = np.minimum(a, 65504.)
    e = np.where(a > 0, np.maximum(np.frexp(a)[1] - 1, -14), -14)
    m = np.floor(np.ldexp(a, f-e) + .5).astype(np.int32)
    return np.minimum(((e+14) << f) + m, (31 << f)-1).astype(np.uint16)


def gain(u, f):
    e = (u >> f).astype(np.int32)
    require((e < 31).all(), "reserved exponent")
    m = (u & ((1 << f)-1)).astype(float) + (e > 0)*(1 << f)
    return np.ldexp(m, np.maximum(e, 1)-15-f)


def _assigner(z, b, polar):
    if not polar:
        lut = levels(b)
        mids = (lut[:-1] + lut[1:]) * .5

        def scalar(s):
            i = np.searchsorted(mids, z/np.maximum(s, 1e-30)[:, None]).astype(np.uint8)
            return i, lut[i]
        return scalar

    # Closest sector in each shell is independent of the positive gain.
    xy = z.reshape(len(z), 32, 2)
    theta = np.arctan2(xy[..., 1], xy[..., 0]) / (2*np.pi)
    counts, radii = RINGS[b]
    offsets = np.cumsum([0] + counts[:-1])
    phi = [gyroid_phase(j) for j in range(len(counts))]
    idx = np.floor(theta[..., None]*counts - phi + .5).astype(np.int32)
    candidates = (idx % counts + offsets).astype(np.uint16)
    lut = panels(b)
    dot2 = 2*np.einsum('nji,njki->njk', xy, lut[candidates])
    norm = np.square(radii)

    def radial(s):
        shell = np.argmin(s[:, None, None]*norm - dot2, axis=2)
        k = np.take_along_axis(candidates, shell[..., None], axis=2)[..., 0]
        digits = np.stack((k & ((1 << b)-1), k >> b), axis=2)
        return digits.reshape(z.shape).astype(np.uint8), lut[k].reshape(z.shape)
    return radial


def _fit(w, b, d, f, modes, metric, starts):
    best = np.full(len(w), np.inf)
    meta = np.zeros(len(w), dtype=np.uint16)
    ids = np.zeros(w.shape, dtype=np.uint8)
    rms = np.sqrt(np.mean(w*w, axis=1))
    for mode in modes:
        if b == 5 and mode >= 2:
            continue
        z = (w*d) @ H if mode & 1 else w
        nearest = _assigner(z, b, mode >= 2)
        for a in starts:
            s = gain(gain_code(a*rms, f), f)
            for _ in range(3):
                _, c = nearest(s)
                r = np.sum(z*c, axis=1)/np.sum(c*c, axis=1)
                u = gain_code(np.maximum(r, 0.), f)
                s = gain(u, f)
            i, c = nearest(s)
            e = z-s[:, None]*c
            if metric is None:
                loss = np.sum(e*e, axis=1)
            else:
                if mode & 1:
                    e = (e @ H)*d
                loss = np.einsum('ni,nij,nj->n', e, metric, e)
            use = loss < best
            best[use] = loss[use]
            ids[use] = i[use]
            meta[use] = u[use] | (mode << (f+5))
    require(np.isfinite(best).all(), "no eligible candidates")
    return best, meta, ids


