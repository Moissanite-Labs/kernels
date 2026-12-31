"""SphereMap 4. Row-major group-64 CPU reference. No device dependencies."""
from dataclasses import dataclass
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


def pack(ids, b):
    """Last axis of 64 integers to 8*b bytes, little bit first."""
    a = np.asarray(ids)
    require(b in POS and a.ndim >= 1 and a.shape[-1] == G and a.dtype.kind in 'iu'
            and (a >= 0).all() and (a < 1 << b).all(), "code range or shape")
    # Eight codes fit in one uint64 even at five bits.
    u = a.astype(np.uint64).reshape(*a.shape[:-1], 8, 8)
    s = np.arange(8, dtype=np.uint64) * b
    t = np.bitwise_or.reduce(u << s, axis=-1)
    v = t[..., None] >> (np.arange(b, dtype=np.uint64) * 8)
    return v.astype(np.uint8).reshape(*a.shape[:-1], 8*b)


def unpack(data, b):
    d = np.asarray(data)
    require(b in POS and d.ndim >= 1 and d.shape[-1] == 8*b and d.dtype == np.uint8,
            "packed byte count or type")
    u = d.astype(np.uint64).reshape(*d.shape[:-1], 8, b)
    t = np.bitwise_or.reduce(u << (np.arange(b, dtype=np.uint64)*8), axis=-1)
    s = np.arange(8, dtype=np.uint64) * b
    return ((t[..., None] >> s) & ((1 << b)-1)).astype(np.uint8).reshape(*d.shape[:-1], G)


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


@dataclass(frozen=True)
class Packed:
    """Two contiguous planes. For mixed pairs the first width bit is high or base,
    the second is high or base. A single high bit demotes its partner."""
    bits: int
    seed: int
    mixed: bool
    meta: np.ndarray
    data: np.ndarray

    def validate(self):
        b = self.bits
        require(isinstance(b, int) and b in (2, 3, 4) and type(self.mixed) is bool
                and (not self.mixed or b > 2) and isinstance(self.seed, int)
                and 0 <= self.seed < 2**32, "codec parameters")
        require(self.meta.dtype == np.dtype('<u2') and self.meta.ndim == 2
                and self.meta.size > 0 and self.data.dtype == np.uint8
                and self.data.shape == (*self.meta.shape, 8*b), "planes")
        if self.mixed:
            require(self.meta.shape[1] % 2 == 0, "mixed pairs need width divisible by 128")
            t = self.meta.reshape(-1, 2) >> 15
            require((t.sum(axis=1) <= 1).all(), "invalid rate flags")
        f = 9-int(self.mixed)
        require((((self.meta >> f) & 31) != 31).all(), "reserved exponent")
        if self.mixed and b == 4:
            require(((self.meta & 0xc000) != 0xc000).all(), "unsupported 5-bit panel")

    @property
    def shape(self):
        return self.meta.shape[0], self.meta.shape[1]*G

    @property
    def bpw(self):
        return (self.meta.nbytes+self.data.nbytes)*8 / (self.meta.size*G)


def _mixed_fit(w, b, d, modes, metric, starts):
    fits = {j: _fit(w, j, d, 8, modes, metric, starts) for j in (b, b-1, b+1)}
    options = [(b, b), (b+1, b-1), (b-1, b+1)]
    costs = [fits[j][0][::2]+fits[k][0][1::2] for j, k in options]
    pick = np.argmin(costs, axis=0)
    meta = np.empty((len(pick), 2), dtype='<u2')
    data = np.empty((len(pick), 16*b), dtype=np.uint8)
    for p, widths in enumerate(options):
        rows = np.flatnonzero(pick == p)
        pos = 0
        for side, j in enumerate(widths):
            _, header, ids = fits[j]
            ix = 2*rows+side
            meta[rows, side] = header[ix] | (int(j > b) << 15)
            data[rows, pos:pos+8*j] = pack(ids[ix], j)
            pos += 8*j
    return meta.reshape(-1), data.reshape(-1, 8*b)


def quantize(w, bits=4, *, seed=DEFAULT_SEED, mixed=False, modes=(0, 1, 2, 3),
             blocks=None, starts=(1.,), chunk=512):
    """Optional blocks[j] is a 64 by 64 input covariance for group column j."""
    w = numeric(w)
    require(w.ndim == 2 and w.shape[1] % (128 if mixed else 64) == 0
            and np.max(np.abs(w)) <= 65504, "weight shape or range")
    require(type(bits) is int and bits in (2, 3, 4) and type(mixed) is bool
            and (not mixed or bits > 2) and type(seed) is int, "bits or seed")
    require(chunk > 0 and chunk % 2 == 0 and len(modes) > 0
            and all(m in range(4) for m in modes)
            and all(0 < a <= 4 for a in starts), "search parameters")
    n, k = w.shape
    ng = k//G
    ds = signs(k, seed)
    if blocks is not None:
        blocks = numeric(blocks)
        require(blocks.shape == (ng, G, G) and np.allclose(blocks, blocks.transpose(0, 2, 1))
                and np.linalg.eigvalsh(blocks).min() >= -1e-10, "covariance blocks")
    flat = w.reshape(-1, G)
    meta = np.empty(len(flat), dtype='<u2')
    data = np.empty((len(flat), 8*bits), dtype=np.uint8)
    for start in range(0, len(flat), chunk):
        sl = slice(start, start+chunk)
        a = flat[sl]
        col = np.arange(start, start+len(a)) % ng
        h = None if blocks is None else blocks[col]
        if mixed:
            meta[sl], data[sl] = _mixed_fit(a, bits, ds[col], modes, h, starts)
        else:
            _, meta[sl], q = _fit(a, bits, ds[col], 9, modes, h, starts)
            data[sl] = pack(q, bits)
    out = Packed(bits, seed, mixed, meta.reshape(n, ng), data.reshape(n, ng, -1))
    out.validate()
    return out


def _decode(m, data, b, f, d):
    s = gain(m & ((1 << (5+f))-1), f)
    mode = (m >> (f+5)) & 3
    ids = unpack(data, b)
    c = levels(b)[ids]
    sel = mode >= 2
    if np.any(sel):
        p = ids[sel].reshape(-1, 32, 2)
        c[sel] = panels(b)[p[..., 0] + (p[..., 1] << b)].reshape(-1, G)
    rot = (mode & 1) != 0
    c[rot] = (c[rot] @ H)*d[rot]
    return c*s[:, None]


def dequantize(p, chunk=4096):
    p.validate()
    require(chunk > 0 and chunk % 2 == 0, "chunk")
    n, k = p.shape
    ds = signs(k, p.seed)
    out = np.empty((p.meta.size, G))
    b = p.bits
    for start in range(0, len(out), chunk):
        sl = slice(start, start+chunk)
        o = out[sl]
        m = p.meta.ravel()[sl]
        a = p.data.reshape(-1, b*8)[sl]
        d = ds[np.arange(start, start+len(m)) % len(ds)]
        if not p.mixed:
            o[:] = _decode(m, a, b, 9, d)
            continue
        t = m.reshape(-1, 2) >> 15
        for flags, widths in [((0, 0), (b, b)), ((1, 0), (b+1, b-1)), ((0, 1), (b-1, b+1))]:
            rows = np.flatnonzero((t == flags).all(axis=1))
            if not len(rows):
                continue
            pos = 0
            for side, j in enumerate(widths):
                ix = 2*rows+side
                raw = a.reshape(-1, 16*b)[rows, pos:pos+8*j]
                o[ix] = _decode(m[ix], raw, j, 8, d[ix])
                pos += 8*j
    return out.reshape(n, k)
