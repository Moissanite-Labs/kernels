"""Pure-stdlib CPU reference for the causal dilated triangular solve.

Reproduces the seeded inputs, the forward recurrence, the reverse-scan
adjoint, and all three VJP gradients using only int, float, Fraction,
random, and struct. No torch, no triton, no numpy.

The forward recurrence on each lane is

    x[t] = (y[t] + C * b[t] * x[t-d]) / (1 + C * a[t])   for t >= d
    x[t] =  y[t] / (1 + C * a[t])                         for t <  d

which solves (I + C*L) x = y where L[t][t-d] = -b[t].

The adjoint solves (I + C*L^T) z = g by the reverse scan

    z[t] = (g[t] + C * b[t+d] * z[t+d]) / (1 + C * a[t])  for t+d < T
    z[t] =  g[t] / (1 + C * a[t])                          for t+d >= T

and the vector-Jacobian products are

    grad_y[t] = z[t]
    grad_a[t] = -C * z[t] * x[t]
    grad_b[t] =  C * z[t] * x[t-d]   (0 when t < d)
"""

import random
import struct
from fractions import Fraction

C = 0.325
T_GRID = (64, 128, 256, 512)
D_GRID = (1, 2, 4, 8, 16, 32)
LANES = 4


def to_fp32(x):
    """Round an FP64 value to the nearest FP32, returned as FP64."""
    return struct.unpack('f', struct.pack('f', x))[0]


def seeded_inputs(t, d):
    """Regenerate the exact FP32 input tensors for configuration (t, d).

    Returns (y, a, b, g), each a list of LANES lists of length t.
    """
    rng = random.Random(180001 + 100 * t + d)

    def make(lo, hi):
        return [[to_fp32(rng.uniform(lo, hi)) for _ in range(t)]
                for _ in range(LANES)]

    y = make(-1.0, 1.0)
    a = make(0.6, 1.4)
    b = make(-0.8, 0.8)
    g = make(-1.0, 1.0)
    return y, a, b, g


def forward_fp64(y, a, b, c, d):
    """Forward recurrence in FP64. Returns x as [lanes][t]."""
    t = len(y[0])
    x = [[0.0] * t for _ in range(len(y))]
    for ln in range(len(y)):
        row = x[ln]
        for i in range(t):
            inv = 1.0 / (1.0 + c * a[ln][i])
            prev = row[i - d] if i >= d else 0.0
            row[i] = (y[ln][i] + c * b[ln][i] * prev) * inv
    return x


def adjoint_fp64(g, a, b, c, d):
    """Reverse-scan adjoint in FP64. Returns z as [lanes][t]."""
    t = len(g[0])
    z = [[0.0] * t for _ in range(len(g))]
    for ln in range(len(g)):
        row = z[ln]
        for i in range(t - 1, -1, -1):
            inv = 1.0 / (1.0 + c * a[ln][i])
            if i + d < t:
                row[i] = (g[ln][i] + c * b[ln][i + d] * row[i + d]) * inv
            else:
                row[i] = g[ln][i] * inv
    return z


def vjp_fp64(x, z, c, d):
    """VJP gradients from forward solution x and adjoint z.

    Returns (grad_y, grad_a, grad_b), each [lanes][t].
    """
    t = len(x[0])
    lanes = len(x)
    grad_y = [row[:] for row in z]
    grad_a = [[-c * z[ln][i] * x[ln][i] for i in range(t)]
              for ln in range(lanes)]
    grad_b = [[c * z[ln][i] * (x[ln][i - d] if i >= d else 0.0)
               for i in range(t)] for ln in range(lanes)]
    return grad_y, grad_a, grad_b


def dense_forward_fp64(y, a, b, c, d):
    """Dense triangular solve via explicit forward substitution.

    Builds M = diag(1 + c*a) - diag(c*b[d:], offset=-d) implicitly and
    solves M x = y column by column. Independent of forward_fp64: this
    walks the matrix rows directly rather than scanning the recurrence.
    """
    t = len(y[0])
    x = [[0.0] * t for _ in range(len(y))]
    for ln in range(len(y)):
        for i in range(t):
            s = y[ln][i]
            j = i - d
            while j >= 0:
                # M[i][j] is nonzero only when j == i - d
                if j == i - d:
                    s += c * b[ln][i] * x[ln][j]
                j -= d
            x[ln][i] = s / (1.0 + c * a[ln][i])
    return x


def residual_fp64(x, y, a, b, c, d):
    """Compute r = M x - y in FP64. Should be near zero for a correct x."""
    t = len(x[0])
    worst = 0.0
    for ln in range(len(x)):
        for i in range(t):
            mx = (1.0 + c * a[ln][i]) * x[ln][i]
            if i >= d:
                mx -= c * b[ln][i] * x[ln][i - d]
            r = abs(mx - y[ln][i])
            if r > worst:
                worst = r
    return worst


def forward_exact(y, a, b, c, d):
    """Forward recurrence in exact rational arithmetic via Fraction.

    Every input FP64 is converted to its exact Fraction value, so the
    result is the exact rational solution of the recurrence on those
    inputs. Used on small configurations as an exactness check.
    """
    cf = Fraction(c).limit_denominator(10 ** 12)
    t = len(y[0])
    x = [[Fraction(0) for _ in range(t)] for _ in range(len(y))]
    for ln in range(len(y)):
        for i in range(t):
            ai = Fraction(a[ln][i])
            bi = Fraction(b[ln][i])
            yi = Fraction(y[ln][i])
            inv = Fraction(1) / (Fraction(1) + cf * ai)
            prev = x[ln][i - d] if i >= d else Fraction(0)
            x[ln][i] = (yi + cf * bi * prev) * inv
    return x


def residual_exact(x, y, a, b, c, d):
    """Exact rational residual M x - y. Returns the max absolute Fraction."""
    cf = Fraction(c).limit_denominator(10 ** 12)
    t = len(x[0])
    worst = Fraction(0)
    for ln in range(len(x)):
        for i in range(t):
            mx = (Fraction(1) + cf * Fraction(a[ln][i])) * x[ln][i]
            if i >= d:
                mx -= cf * Fraction(b[ln][i]) * x[ln][i - d]
            r = abs(mx - Fraction(y[ln][i]))
            if r > worst:
                worst = r
    return worst
