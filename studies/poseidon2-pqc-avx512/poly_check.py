"""Exact integer certificates and a separate root-evaluation oracle for poly.c."""
import ctypes as ct
from functools import cache
from itertools import product
from random import Random
from hashlib import sha256

K, D = 3329, 8380417
PARAMS = (("kem3", K, 3, 3), ("kem4", K, 4, 4),
          ("dsa65", D, 6, 5), ("dsa87", D, 8, 7))
U32, I16 = ct.c_uint32, ct.c_int16


def check(condition, *description):
    if not condition:
        raise ArithmeticError(description)


def fit(lo, hi, bits, label, unsigned=False):
    """Closed interval inclusion in the specified machine type."""
    base = 1 << (bits - (0 if unsigned else 1))
    check((0 if unsigned else -base) <= lo <= hi < base,
          label, (lo, hi), bits, unsigned)
    return lo, hi


def bounds_mul(x, y, width, label):
    extrema = [a*b for a in x for b in y]
    return fit(min(extrema), max(extrema), width, label)


def redc(t, q, w):
    """m=signed_w(t*q^-1), REDC=(t-m*q)/2^w, including low-word projections."""
    b = 1 << w
    inv = -3327 if q == K else 58728449
    check((q*inv) % b == 1, "Montgomery inverse")
    lo, hi = fit(*t, 2*w, "Montgomery input")
    word = (-b//2, b//2-1)
    # MULLO extracts a word of an exact double-width product. VPMULDQ
    # reads a signed low dword from the qword produced by the previous op.
    bounds_mul(word, (inv, inv), 2*w, "signed low word * inverse")
    a, c = bounds_mul(word, (q, q), 2*w, "m*q")
    L, H = fit(lo-c, hi-a, 2*w, "Montgomery numerator")
    # The low words cancel identically. K subtracts signed high words,
    # D first subtracts in double width and then picks the high word.
    fit((lo >> w) - (c >> w), (hi >> w) - (a >> w), w, "high difference")
    return fit(-((-L)//b), H//b, w, "Montgomery quotient")


def canon(interval, q, w):
    lo, hi = interval
    check(-q < lo <= hi < q, "single masked addition sufficient", interval, q)
    if lo < 0:
        fit(lo+q, min(hi, -1)+q, w, "masked addition")
    return 0, q-1


def add_eager(q, w):
    fit(0, 2*q-2, w, "canonical sum")
    fit(0, q-2, w, "sum minus q in selected lanes")
    return 0, q-1


def barrett_certificate():
    # Superset of all inputs to the one lazy normalization stage.
    lo, hi = -30720, 30719
    a, b = bounds_mul((lo, hi), (20159, 20159), 32, "Barrett product")
    fit(a >> 16, b >> 16, 16, "Barrett high word")
    c, d = fit((a >> 16)*32 + (1 << 14), (b >> 16)*32 + (1 << 14), 32,
               "MULHRS rounded product")
    L, H = fit(c >> 15, d >> 15, 16, "Barrett quotient")
    fit(K*L, K*H, 16, "Barrett multiple")
    # Residual and quotient are coupled, so evaluate the integer image exactly.
    for x in range(lo, hi+1):
        m = (((20159*x >> 16)*32 + (1 << 14)) >> 15)
        check(m == (x+K//2)//K and -(K//2) <= x-m*K <= K//2, "Barrett", x)
    return lo, hi


def certificate(name, q, l, bar_domain):
    w, n = (16, 128) if q == K else (32, 256)
    h, b = q//2, 1 << w
    one = (0, q-1)
    twiddle = (-h, h)
    fit(*one, w, "canonical input and packed input")
    fit(0, (q-1)**2, 64, "power table product", True)
    fit(0, (q-1)*b, 64, "twiddle left shift", True)
    fit(*twiddle, w, "centered twiddles")
    # Scalar C expressions use positive residues and a uint64_t product.
    fit(0, q-1+(q-1)**2+((q-1)**3 if q == K else 0), 64,
        "scalar base and row update", True)
    fit(0, 2*q-1, 32, "scalar butterfly sum or biased difference", True)
    fit(0, (2*q-1)*(q-1), 64, "scalar butterfly and scale product", True)
    check((3303 if q == K else 8347681)*n % q == 1, "scalar normalizer")
    if q == K:
        gamma_b = redc(bounds_mul(one, twiddle, 32, "gamma*b1"), q, w)
        canon(gamma_b, q, w)
        count = 2
    else:
        # MADD52LO exact because both the inputs and their full product fit.
        fit(0, (q-1)**2, 52, "IFMA full product", True)
        count = 1
    term = count*(q-1)**2
    for j in range(1, l+1):
        fit(0, j*term, 2*w, "VNNI or IFMA accumulation")
    canon(redc((0, term), q, w), q, w)
    add_eager(q, w)
    lazy = redc((0, l*term), q, w)
    stages = [lazy]
    for s in range(int(q == K), 8):
        # In eager mode both outputs remain canonical after every stage.
        add_eager(q, w)
        diff = fit(1-q, q-1, w, "eager raw difference")
        canon(diff, q, w)
        canon(redc(bounds_mul(one, twiddle, 2*w, "eager twist"), q, w), q, w)
        lo, hi = lazy
        plus = fit(2*lo, 2*hi, w, "lazy sum")
        minus = fit(lo-hi, hi-lo, w, "lazy difference")
        twist = redc(bounds_mul(minus, twiddle, 2*w, "lazy twist"), q, w)
        lazy = min(plus[0], twist[0]), max(plus[1], twist[1])
        if q == K and s == 3:
            check(bar_domain[0] <= lazy[0] <= lazy[1] <= bar_domain[1],
                  "Barrett precondition", lazy)
            lazy = -h, h
        stages.append(lazy)
    scale = 1441 if q == K else 41978
    check(n*scale % q == b*b % q, "two Montgomery factors")
    for x in (one, lazy):
        canon(redc(bounds_mul(x, (scale, scale), 2*w, "scale"), q, w), q, w)
    print("PolyVec bounds", name, "dot_max", l*term, "post_REDC_and_INTT", stages)


def bitrev(i, n):
    return int(format(i, "0%db" % (n.bit_length()-1))[::-1], 2)


@cache
def roots(q, n):
    g = 17 if q == K else 1753
    check(pow(g, n, q) == q-1, "primitive root")
    return tuple(pow(g, 2*bitrev(i, n)+1, q) for i in range(n))


@cache
def cyclic_factors(n, q):
    g, size = (17, 128) if q == K else (1753, 256)
    return tuple(pow(g, -2*i*(size//n), q) for i in range(n//2))


def cyclic_inverse(v, q):
    """Unnormalized inverse DFT in natural order, splitting even/odd frequencies."""
    if len(v) == 1:
        return v
    a, b = cyclic_inverse(v[::2], q), cyclic_inverse(v[1::2], q)
    wb = [(w*y) % q for w, y in zip(cyclic_factors(len(v), q), b)]
    return ([(x+y) % q for x, y in zip(a, wb)] +
            [(x-y) % q for x, y in zip(a, wb)])


@cache
def inverse_plan(q):
    g, n = (17, 128) if q == K else (1753, 256)
    return ([bitrev(i, n) for i in range(n)],
            [pow(n*pow(g, i, q), -1, q) for i in range(n)])


def from_evaluations(v, q):
    order, unscale = inverse_plan(q)
    spectrum = [v[i] for i in order]
    sums = cyclic_inverse(spectrum, q)
    return [(x*y) % q for x, y in zip(sums, unscale)]


def reference(a, b, q, k, l):
    result = []
    for r in range(k):
        t = [0]*256
        for j in range(l):
            y = b[256*j:256*(j+1)]
            p = 256*(r*l+j)
            x = a[p:p+256]
            if q == K:
                for i, z in enumerate(roots(K, 128)):
                    h = i*2
                    t[h] += x[h]*y[h] + x[h+1]*y[h+1]*z
                    t[h+1] += x[h]*y[h+1] + x[h+1]*y[h]
            else:
                t = [s + u*v for s, u, v in zip(t, x, y)]
        if q == K:
            u, v = from_evaluations(t[::2], q), from_evaluations(t[1::2], q)
            for x, y in zip(u, v):
                result.extend((x, y))
        else:
            result.extend(from_evaluations(t, q))
    return result


def k_edges(lib, domain):
    test = lib.poly_test_k_base
    test.argtypes = [ct.POINTER(U32)]*3
    test.restype = None
    alphabet = (0, 1, K//2, K//2+1, K-2, K-1)
    out = (U32*256)()
    binv = pow(1 << 16, -1, K)
    for u, v, x, y in product(alphabet, repeat=4):
        a = (U32*256)(*([u, v]*128))
        b = (U32*256)(*([x, y]*128))
        test(out, a, b)
        odd = (u*y+v*x)*binv % K
        for i, z in enumerate(roots(K, 128)):
            check(out[2*i] == (u*x+z*v*y)*binv % K and out[2*i+1] == odd,
                  "base pair", i, u, v, x, y)

    test = lib.poly_test_k_red
    test.argtypes = [ct.POINTER(I16)]*4 + [ct.c_size_t]
    test.restype = None
    values = range(domain[0], domain[1]+1)
    n = len(values)
    check(n % 32 == 0, "SIMD test blocking")
    raw, bar, mont = (I16*n)(*values), (I16*n)(), (I16*n)()
    y_values = (-1664, -1663, -1, 0, 1, 1441, 1663, 1664)
    for y in y_values:
        test(bar, mont, raw, (I16*n)(*([y]*n)), n)
        for i, x in enumerate(values):
            t = x*y
            expected = (t - ((t*(-3327)+32768) % 65536-32768)*K) // 65536
            check(bar[i] == (x+K//2) % K - K//2 and mont[i] == expected
                  and expected % K == t*binv % K, "Barrett or Montgomery", x, y)
    print("ML-KEM edge checks", len(alphabet)**4*128, "base pairs,",
          n, "Barrett inputs,", n*len(y_values), "Montgomery products")


def differential(lib, digest):
    rng = Random(520203204)
    for name, q, k, l in PARAMS:
        funcs = []
        for variant in ("scalar", "eager", "delayed"):
            kernel = getattr(lib, "poly_"+name+"_"+variant)
            kernel.argtypes = [ct.POINTER(U32)]*3
            kernel.restype = None
            funcs.append(kernel)
        edges = (0, 1, q//2, q//2+1, q-2, q-1)
        for case in range(40):
            def generate(n):
                if case < 6:
                    return [edges[case]]*n
                if case < 8:
                    return [rng.choice(edges) for _ in range(n)]
                return [rng.randrange(q) for _ in range(n)]
            a, b = generate(k*l*256), generate(l*256)
            expect = reference(a, b, q, k, l)
            arr_a, arr_b = (U32*len(a))(*a), (U32*len(b))(*b)
            digest.update(bytes((U32*len(expect))(*expect)))
            for kernel in funcs:
                out = (U32*len(expect))()
                ct.memset(out, 0xff, ct.sizeof(out))
                kernel(out, arr_a, arr_b)
                if out[:] != expect:
                    pos = next(i for i, v in enumerate(expect) if out[i] != v)
                    raise ArithmeticError((kernel.__name__, case, pos, out[pos], expect[pos]))
        print("PolyVec", name, "32 random + 8 edge matrices,", 40*k, "inverse transforms per variant")


def verify(lib):
    lib.poly_init.argtypes = []
    lib.poly_init.restype = None
    lib.poly_init()
    domain = barrett_certificate()
    for name, q, _, l in PARAMS:
        certificate(name, q, l, domain)
    k_edges(lib, domain)
    digest = sha256()
    differential(lib, digest)
    print("PolyVec PASS oracle SHA-256", digest.hexdigest())
