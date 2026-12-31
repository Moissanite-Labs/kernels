"""Integer interval transfers for both schedules in generate_pose.py.

The two parity streams have identical bounds. A bit-field extraction or lane
permutation is a projection, not a full-width arithmetic multiplication.
All intervals include both endpoints and use Python integers.
"""
B, R = 1 << 31, 1 << 32


def need(ok, *msg):
    if not ok:
        raise ArithmeticError(msg)


def fit(x, bits, unsigned=False):
    lim = 1 << (bits-int(not unsigned))
    need((0 if unsigned else -lim) <= x[0] <= x[1] < lim, x, bits, unsigned)
    return x


def plus(x, y):
    return x[0]+y[0], x[1]+y[1]


def minus(x, y):
    return x[0]-y[1], x[1]-y[0]


def mul(x, y):
    values = [a*b for a in x for b in y]
    return min(values), max(values)


class Bounds:
    def __init__(self, cfg, lazy):
        self.c = cfg
        self.lazy = lazy
        self.p, self.t = cfg['p'], cfg['t']
        self.word = (0, self.p-1)
        self.bear = self.p != B-1
        self.max_numerator = self.max_wide = self.max_fold = self.sboxes = 0

    def positive(self, x):
        fit(x, 32)
        need(-self.p <= x[0] <= x[1] < self.p, "negative correction", x)
        if x[0] < 0:
            fit((x[0]+self.p, min(-1, x[1])+self.p), 32)
        return self.word

    def canonical(self, x):
        fit(x, 32, True)
        need(x[1] < 2*self.p, "subtract once", x)
        if x[1] >= self.p:
            fit((0, x[1]-self.p), 32)
        return self.word

    def add(self, a, b):
        return self.canonical(plus(a, b))

    def sub(self, a, b):
        return self.positive(minus(a, b))

    def times(self, a, b, square=False, finish=False):
        # vpmuldq sign-extends the selected low dwords.
        fit(a, 32)
        fit(b, 32)
        z = mul(a, b)
        if square:
            need(a == b, "square")
            z = 0, max(abs(a[0]), abs(a[1]))**2
        lo, hi = fit(z, 64)
        p = self.p
        if self.bear:
            inv = pow(p, -1, R)
            if inv >= B:
                inv -= R
            need(inv*p % R == 1, "REDC inverse")
            low = (-B, B-1)
            fit(mul(low, (inv, inv)), 64)
            mq = fit(mul(low, (p, p)), 64)
            l, h = fit(minus(z, mq), 64)
            self.max_numerator = max(self.max_numerator, -l, h)
            # The two low words agree exactly, so divide the interval
            # restricted to multiples of R and extract the signed high word.
            out = fit((-((-l)//R), h//R), 32)
            need(-p < out[0] and out[1] < p, "REDC closure", out)
            return self.positive(out) if finish or not self.lazy else out
        high = fit((lo//B, hi//B), 32)
        low = (0, p)
        if not self.lazy:
            return self.canonical(plus(high, low))
        # Square or nonnegative high: (low-p)+high. Negative high: low+high.
        if square:
            need(high[0] >= 0, "unconditional low subtraction")
        pieces = []
        if high[1] >= 0:
            neg = fit(minus(low, (p, p)), 32)
            pieces.append(fit(plus(neg, (max(0, high[0]), high[1])), 32))
        if high[0] < 0:
            pieces.append(fit(plus(low, (high[0], min(-1, high[1]))), 32))
        out = min(x for x, _ in pieces), max(y for _, y in pieces)
        need(-p <= out[0] <= out[1] < p, "M31 closure", out)
        return out

    def sbox(self, a, c):
        self.sboxes += 1
        p = self.p
        c = (c*(R if self.bear else 1)) % p
        if self.lazy:
            c -= p
            x = fit(plus(a, (c, c)), 32)
        else:
            x = self.add(a, (c, c))
        x2 = self.times(x, x, True)
        if self.c["alpha"] == 3:
            return self.times(x2, x)
        x4 = self.times(x2, x2, True)
        if self.c["alpha"] == 5:
            return self.times(x4, x)
        return self.times(self.times(x2, x), x4)

    def fold(self, z, extra=False):
        lo, hi = fit(z, 64, True)
        self.max_wide = max(self.max_wide, hi)
        high = fit((lo//B, hi//B), 32, True)
        delta = B-self.p
        prod = fit(mul(high, (delta, delta)), 64 if extra else 32, True)
        out = fit(plus((0, B-1), prod), 64 if extra else 32, True)
        if extra:
            return self.fold(out)
        self.max_fold = max(self.max_fold, out[1])
        return self.canonical(out)

    def total(self, v):
        if not self.lazy:
            s = v[0]
            for x in v[1:]:
                s = self.add(s, x)
            return s
        s = (0, 0)
        for i in range(0, len(v), 2):
            pair = plus(v[i], v[i+1] if i+1 < len(v) else (0, 0))
            s = fit(plus(s, fit(pair, 32, True)), 64, True)
        return self.fold(s, len(v) > 14 and self.c['alpha'] == 7)

    def block(self, v):
        def add(x, y):
            return fit(plus(x, y), 64) if self.lazy else self.add(x, y)

        a, b, c, d = v
        for x in v:
            fit(x, 32)
            fit(mul(x, (1, 1)), 64)
        ab, cd = add(a, b), add(c, d)
        s = add(ab, cd)
        if self.lazy:
            s = add(s, (7*self.p, 7*self.p))
        tails = [add(ab, b), add(b, add(c, c)), add(cd, d), add(d, add(a, a))]
        out = [add(s, x) for x in tails]
        return [self.fold(x) for x in out] if self.lazy else out

    def external(self, v):
        tmp = []
        for i in range(0, self.t, 4):
            tmp.extend(self.block(v[i:i+4]))
        sums = [self.total(tmp[j::4]) for j in range(4)]
        return [self.add(x, sums[i % 4]) for i, x in enumerate(tmp)]

    def diagonal(self, x, d, total):
        p = self.p
        m = min(d, p-d)
        neg = d != m
        if m <= 4:
            y = x
            if m > 1:
                y = self.add(x, x)
                if m > 2:
                    y = self.add(y, x if m == 3 else y)
        elif self.bear:
            inv = pow(d, -1, p)
            f = min(inv, p-inv)
            neg = inv != f
            need(f & (f-1) == 0 and (p-1) % f == 0, "dyadic")
            C = (p-1)//f
            need((-C*f) % p == 1, "inverse")
            product = fit(mul((0, f-1), (C, C)), 32)
            y = self.sub((0, (p-1)//f), product)
        else:
            k = d.bit_length()-1
            need(d == 1 << k and 1 <= k <= 22, "rotation")
            fit(plus(x, x), 32, True)
            # VPSHLDD concatenates the dwords and selects 32 bits.
            # Masking bit 31 leaves a 31-bit rotation. All-ones is
            # unreachable since only all-ones rotates to all-ones.
            fit((0, ((p-1)<<32) | (2*(p-1))), 64, True)
            fit((0, R-1), 32, True)
            y = self.word
        return (self.sub if neg else self.add)(total, y)

    def internal(self, v, c):
        x = self.sbox(v[0], c)
        if self.lazy:
            x = self.positive(x)
            rest = self.total(v[1:])
            need(self.c["diag"][0] == self.p-2, "first diagonal")
            start = [self.sub(rest, x)]
            total = self.add(rest, x)
        else:
            v = [x] + v[1:]
            start = []
            total = self.total(v)
        return start + [self.diagonal(v[j], self.c["diag"][j], total)
                        for j in range(len(start), self.t)]

    def run(self):
        p = self.p
        v = [self.word]*self.t
        if self.bear:
            z = R**2 % p
            v = [self.times(x, (z, z), finish=True) for x in v]
        v = self.external(v)
        for j, cs in enumerate(self.c['external']):
            if j == 4:
                for c in self.c['internal']:
                    v = self.internal(v, c)
                    need(v == [self.word]*self.t, "internal endpoint")
            v = self.external([self.sbox(x, c) for x, c in zip(v, cs)])
            need(v == [self.word]*self.t, "external endpoint")
        if self.bear:
            v = [self.times(x, (1, 1), finish=True) for x in v]
        need(v == [self.word]*self.t and self.sboxes == 8*self.t+self.c['rp'], "coverage")


def verify(cfg):
    # Every scalar operation reduces before the next round. The following
    # maxima dominate all partial sums, products and fixed exponent chains.
    t, h = cfg['t'], cfg['p']-1
    fit((0, 2*h), 32, True)
    for high in (h*h, 7*h, (t//4+1)*h, t*h, t*h+h*h):
        fit((0, high), 64, True)
    for lazy in (False, True):
        proof = Bounds(cfg, lazy)
        proof.run()
        if lazy:
            print(f"{cfg['name']} bounds scalar/eager/delayed PASS S-boxes={proof.sboxes} "
                  f"wide sum<={proof.max_wide} final fold<={proof.max_fold} "
                  f"max |REDC numerator|<={proof.max_numerator}")
