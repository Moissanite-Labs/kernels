from functools import lru_cache

import numpy as np

G = 64
DEFAULT_SEED = 20261227
POS = {
    2: [0.45278003, 1.51041761],
    3: [0.24509418, 0.75600528, 1.34390928, 2.15194570],
    4: [
        0.12841796875,
        0.387939453125,
        0.65673828125,
        0.9423828125,
        1.255859375,
        1.6181640625,
        2.068359375,
        2.732421875,
    ],
    5: [
        0.06588966,
        0.19805183,
        0.33137831,
        0.46669952,
        0.60493362,
        0.74713570,
        0.89456512,
        1.04878332,
        1.21180438,
        1.38634034,
        1.57622808,
        1.78723322,
        2.02872840,
        2.31773940,
        2.69111958,
        3.26073249,
    ],
}
RINGS = {
    2: ([6, 10], [0.7462182, 1.81796619]),
    3: (
        [4, 10, 15, 18, 17],
        [0.29244301, 0.73213829, 1.22113134, 1.79710536, 2.58170160],
    ),
    4: (
        [6, 13, 19, 25, 30, 33, 35, 36, 33, 26],
        [
            0.20126356,
            0.44618931,
            0.68848744,
            0.93723791,
            1.19902336,
            1.47959842,
            1.78969132,
            2.14976136,
            2.59785674,
            3.23899265,
        ],
    ),
}
H = np.ones((1, 1))
for _ in range(6):
    H = np.kron(H, [[1.0, 1.0], [1.0, -1.0]])
H /= 8
H.flags.writeable = False


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def numeric(a):
    a = np.asarray(a)
    require(a.dtype.kind in "fiu" and a.size > 0, "expected real numeric data")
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
    x, y, z = np.pi * (np.array([1.0, 3.0, 5.0]) * i + 0.5) / 8
    g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    return 0.5 if g < 0 else 0.0


@lru_cache(None)
def panels(b):
    """Code id increases first with sector, then shell."""
    counts, radii = RINGS[b]
    table = []
    for j, (n, r) in enumerate(zip(counts, radii)):
        t = (np.arange(n) + gyroid_phase(j)) * (2 * np.pi / n)
        table.append(r * np.stack((np.cos(t), np.sin(t)), axis=1))
    out = np.concatenate(table)
    out.flags.writeable = False
    return out


NF4 = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ]
)
