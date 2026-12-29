"""Independent integer identities, range certificates and black-box differential tests."""
import array
import hashlib
import itertools
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

BB, KB, M, G = 2013265921, 2130706433, 2147483647, 18446744069414584321
R = 2**32
BIN = Path(__file__).resolve().with_name("avx512_kernels")
SEED = 20261229
rng = random.Random(SEED)
digest = hashlib.sha256()


def need(ok, why):
    if not ok:
        raise ArithmeticError(why)


def interval(name, lo, hi, bits=63):
    peak = max(abs(lo), abs(hi))
    need(lo <= hi and peak < 1 << bits, (name, lo, hi, bits))
    print(f"{name} [{lo},{hi}] <2^{bits} spare_bits={bits-peak.bit_length()} slack={2**bits-peak}")


def sym(name, maximum, bits=63):
    interval(name, -maximum, maximum, bits)


def unsigned(name, maximum, bits=64):
    interval(name, 0, maximum, bits)


def prime_proof(p, factors):
    # Lucas certificate with complete, trial-divided factorization of p-1.
    need(math.prod(factors) == p-1, (p, factors))
    for q in set(factors):
        need(q >= 2 and all(q % k for k in range(2, math.isqrt(q)+1)), q)
    for a in range(2, 1000):
        if pow(a, p-1, p) == 1 and all(math.gcd(pow(a, (p-1)//q, p)-1, p) == 1 for q in set(factors)):
            print("Lucas prime", p, "witness", a)
            return
    raise ArithmeticError(p)


def bear_bounds(p, beta, slope):
    h = p//2
    need(pow(beta, h, p) == p-1 and p % 4 == 1 and pow(7, h, p) == 1, p)
    need(p*(2-p) % R == 1, p)
    print("Bear", p, beta)
    sym("centered add/sub", 2*h, 31)
    sym("centered product", h*h)
    sym("scale biased numerator", slope*h+2**30)
    sym("scale raw and quotient times p", max(beta*h, ((slope*h+2**30)//2**31)*p))
    # Each dyadic quotient cell is an integer interval. Extremize at its endpoints.
    extrema = []
    for q in range(-8, 9):
        a = max(-h, (q*2**31-2**30+slope-1)//slope)
        b = min(h, ((q+1)*2**31-2**30-1)//slope)
        if a <= b:
            extrema.extend((beta*a-q*p, beta*b-q*p))
    need((slope*h+2**30)//2**31 <= 8, "quotient cells")
    interval("twist exact", min(extrema), max(extrema), 31)
    u = max(map(abs, extrema))
    need(u <= (abs(beta*2**31-p*slope)*h+p*2**30)//2**31, "twist bound")
    sym("signed m*p or low-limb inverse multiply", 2**31*p)
    unsigned("unsigned m*p", (R-1)*p)
    for d in (2, 4):
        for k in range(d):
            t = h*((k+1)*h+(d-k-1)*u)
            sym(f"ext{d} t{k}", t)
            sym(f"ext{d} numerator{k}", t+p*2**31)
            need((t+p*2**31)//R <= h+p, "center correction")
    sym("dot4 / FRI / final r4 numerator", 4*h*h+p*2**31)
    need((4*h*h+p*2**31)//R < p, "last r4")
    unsigned("domain setup", (R-1)*(p-1))
    unsigned("CRT build", (p-1)*(p+3)+p-1)
    sym("scalar exact before remainder", (1+3*beta)*h*h*(p-1), 127)
    unsigned("r2 canonical product", (p-1)**2)
    interval("r2 pre-shift difference", -(R-1)*p, (p-1)**2)
    need((p-1)**2//R <= h, "r2 correction")
    for d in (2,4,7,8):
        t = d*h*h
        sym(f"matrix{d} numerator before split", t)
        lower, upper = (-(p-1),0) if d <= 4 else (-h,h+1)
        lo, hi = (-t)//R+lower, t//R+upper
        interval(f"matrix{d} quotient",lo,hi)
        need(lo >= -p-h and hi <= (h if d <= 4 else p+h), "postcondition")
    # Check a degree-six interpolation identity on a basis at seven distinct points.
    pts = (0,1,-1,2,-2,3)
    for m in range(7):
        for x in range(7):
            lead = int(m == 6)
            v = lead*x**6
            for a in pts:
                f = math.prod(x-b for b in pts if b != a)
                g = math.prod(a-b for b in pts if b != a)
                v += (a**m-lead*a**6)*f*pow(g,-1,p)
            need((v-x**m)%p == 0, "CRT identity")


def wide_bounds():
    e, l = R-1, 2**52
    need(G == R*R-e and pow(7,G//2,G) == G-1 and pow(7,(G-1)//3,G) == G-R, "Gold basis")
    need(l*l % G == G-256 and R*e % G == G-1, "Gold fold")
    unsigned("Gold scalar product", (G-1)**2,128)
    unsigned("Gold scalar update", 8*(G-1),128)
    for name, peak in (("aa",e*e),("bb",e*e+e-1),("cc",e*e+e),("hi",e*e),("low word",R*R-1)):
        unsigned("Gold "+name,peak)
    need(max(R*R-1+e*e,R*R-1+7*e,2*G-2) < 2*G, "one carry correction")
    for d in range(1,5):
        w = 7*d-6
        j = max(w,8*(d-1))
        for name, a in (("lo",l-1),("mid",3*(l-1)),("hi",4095**2+2*4094)):
            unsigned(f"Gold{d} {name} inc shift",j*a)
        q = w*3*(l-1)//4096
        interval(f"Gold{d} r", -65536, q-65536)
        v0 = 2**48-65536
        sub = w*(4095**2+2*4094)*256+e
        unsigned(f"Gold{d} subtrahend",sub)
        lo, hi = v0-sub-((q-65536)//R), w*(l-1)+v0+1+e
        interval(f"Gold{d} corrected v",lo,hi,64)
        need(lo >= 0 and R*R-1+hi < 2*G, "Gold final")
    p, h = M,M//2
    need(p%4 == 3 and pow(5,h,p) == p-1, "M31 tower")
    top = (p-1)**2
    unsigned("M31 mul",top)
    need(p+(top>>31) < 2*p, "M31 one fold")
    interval("M2 real",p-1,top+p*(p-1))
    unsigned("M2 imag",2*top)
    need(p+((top+p*(p-1))>>31)<3*p,"M2 one fold")
    v = max(abs(2*(a*c-b*d)-(a*d+b*c)) for a,b,c,d in itertools.product((-1,1),repeat=4))
    need(v == 4, "tower vertices")
    sym("M4 cross", 2*h*h)
    sym("M4 real/imag", (v+2)*h*h)
    sym("M4 high pair",4*h*h)
    interval("M4 unsigned bias", R*p-6*h*h,R*p+6*h*h,64)
    u = max(R*p+6*h*h,top+p*(p-1))
    for i in range(2):
        u = p+(u>>31)
        unsigned(f"M fold{i+1}",u)
    need(u<2*p,"M final")
    unsigned("NTT scalar complex products and bias", 2*p*p,63)
    sym("M NTT r4 terms or half r8", 8*h*h)
    a,b = (-8*h*h)>>31,p+((8*h*h)>>31)
    interval("M signed first fold",a,b)
    t = (2**16+1)*max(-a,b)
    sym("M gamma8 combine",t)
    for r in (t,8*h*h):
        a,b = -r,r
        for i in range(2):
            a,b = a>>31,p+(b>>31)
            interval(f"M finish{i+1}",a,b)
        need(a >= -p-h and b <= p+h,"M centered")


def pq_ranges():
    p = 3329
    need(62209*p % 65536 == 1, "inverse")
    m = p-1
    unsigned("K plan",65535*62209,32)
    sym("K y*p",32768*p,31)
    for i in range(7):
        sym(f"K signed low product {i}", m*32768,31)
        a = 1664*m+32768*p
        sym(f"K numerator {i}",a,31)
        m += a//65536
        sym(f"K output {i}",m,15)
    sym("K final product",m*20159,31)
    sym("K final correction", -((-m*20159)//2**26)*p,15)
    need(m*(20159*p-2**26)<2**26 and m == 16540,"K final")
    p = 8380417
    l = 2**52
    m = p-1
    unsigned("D Shoup setup",(p-1)*l,128)
    for i in range(4):
        a = 2*m*(p-1)
        unsigned(f"D dot and quotient*p {i}",a,52)
        unsigned(f"D high-limb quotient {i}",max(a*(l//p),m*(l-1))//l,52)
        m += 3*p
        unsigned(f"D lazy {i}",m,52)
    need(m*(l%p)<l and m==13*p-1,"D final")
    unsigned("D Barrett residual",2*p-1,52)


def small_constants():
    # Shift-and-add circuits start at x. Each step creates one integer multiple.
    # With up to three operations it suffices to discharge 11 by excluding
    # states with no shifts, one shift, or only one add. Also check the
    # constructive programs and the finite inexpensive shift domain.
    targets = {3:2,7:2,11:4}
    states = {(1,)}
    for cost in range(1,4):
        following = set()
        for state in states:
            values = {a << k for a in state for k in range(1,9)}
            values |= {a+b for a in state for b in state}
            values |= {a-b for a in state for b in state}
            for x in values:
                need(cost >= targets.get(x,0), (cost,state,x))
                following.add(state+(x,))
        states = following
    need((1<<1)+1==3 and (1<<3)-1==7 and (((1<<1)+1)<<2)-1==11,"shift recipes")
    print("integer scales 3,7,11 shift/add costs 2,2,4 (shifts 1..8)")


def bounds():
    for p, factors in [(BB,[2]*27+[3,5]),(KB,[2]*24+[127]),
                       (M,[2,3,3,7,11,31,151,331]),(G,[2]*32+[3,5,17,257,65537]),
                       (3329,[2]*8+[13]),(8380417,[2]*13+[3,11,31])]:
        prime_proof(p,factors)
    small_constants()
    bear_bounds(BB,11,12)
    bear_bounds(KB,3,3)
    wide_bounds()
    pq_ranges()
    pq_extrema()


def pq_extrema():
    from math import gcd

    def require(ok):
        if not ok:
            raise ArithmeticError("interval proof failed")

    def root(k, bits, p, g):
        return pow(g, int(f"{k:0{bits}b}"[::-1], 2), p)

    def extrema(values):
        return min(values), max(values)

    def output_bounds(blocks):
        return min(x for x, _ in blocks), max(y for _, y in blocks)

    q = 3329
    blocks = [(0, q-1)]
    for level in range(7):
        nxt, products, residues = [], [], []
        for i, (l, h) in enumerate(blocks):
            z = root(2**level+i, 7, q, 17)
            c = (65536*z+1664) % q - 1664
            products.extend((l*c, h*c))
            image = sorted({(x*c-q*((x*c*62209+32768) % 65536-32768))//65536
                            for x in range(l, h+1)})
            require(all(b-a <= h-l+1 for a, b in zip(image, image[1:])))
            u, v = image[0], image[-1]
            residues.extend((u, v))
            nxt.extend([(l+u, h+v), (l-v, h-u)])
        blocks = nxt
        print("K", level+1, extrema(products), extrema(residues), output_bounds(blocks))
    require(output_bounds(blocks) == (-12670, 16006))

    q = 8380417
    R = 1 << 52
    mu, rho = divmod(R, q)

    def dot_bounds(w, v, l, h):
        amin, amax = l*(w+v), h*(w+v)
        require(amax < R)
        g = gcd(w, v)
        a, b = w//g, v//g
        gi, ai = pow(q, -1, g), pow(a, -1, b)
        lo = -(-amin*rho//R)
        hi = (amax*rho + q*(R-1))//R
        def feasible(r):
            start = max(-((r-amin)//q), -((R-1-r*mu)//rho))
            end = min((amax-r)//q, r*mu//rho)
            for j in range(start+(-r*gi-start) % g, end+1, g):
                n = (r+q*j)//g
                low = max(l, -((b*h-n)//a))
                high = min(h, (n-b*l)//a)
                if low+(n*ai-low) % b <= high:
                    return True
            return False
        return (next(r for r in range(lo, hi+1) if feasible(r)),
                next(r for r in range(hi, lo-1, -1) if feasible(r)))

    blocks = [(0, q-1)]
    for level in range(4):
        nxt, products, singles, dots, residues = [], [], [], [], []
        for i, (l, h) in enumerate(blocks):
            k = 4**level+i
            z, u, v = (root(j, 8, q, 1753) for j in (k, 2*k, 2*k+1))
            zu, nv = z*u % q, -z*v % q
            require(l >= 0 and h-l+1 >= q and h*(q-1) < R)
            r, s = int(l > 0), q-int(h < q)
            x, y = l+r, h+s
            a, b = l+q-s, h+q-r
            require(min(y-x, b-a)+1 >= 2*q-1)
            e, f = dot_bounds(u, zu, l, h)
            g, j = dot_bounds(v, nv, l, h)
            nxt.extend([(x+e, y+f), (x+2*q-f, y+2*q-e),
                        (a+g, b+j), (a+2*q-j, b+2*q-g)])
            dots.extend((l*(u+zu), l*(v+nv), h*(u+zu), h*(v+nv)))
            products.extend((l*z, h*z))
            residues.extend((e, f, g, j))
            singles.extend((r, s))
        blocks = nxt
        print("D", level+1, extrema(products), extrema(singles),
              extrema(dots), extrema(residues), output_bounds(blocks))
    require(output_bounds(blocks) == (0, 108846386))


def wire(p, op, n, cols, expected):
    kind = "Q" if p in (M,G) and op <= 4 else "I"
    data = struct.pack("<QQQ",p,op,n)+b"".join(array.array(kind,v).tobytes() for v in cols)
    result = subprocess.run([str(BIN),"--wire"],input=data,stdout=subprocess.PIPE,check=True).stdout
    want = b"".join(array.array(kind,v).tobytes() for v in expected)
    if result != want:
        k = next((i for i,(x,y) in enumerate(zip(result,want)) if x!=y),min(len(result),len(want)))
        raise ArithmeticError((p,op,n,"first differing byte",k,len(result),len(want)))
    digest.update(data)
    digest.update(result)


def edges(p):
    return (0,1,2,p-2,p-1,p//2)


def randoms(p,n):
    return [rng.randrange(p) for _ in range(n)]


def vector_test(p, op, cols):
    n = len(cols[0])
    need(n % 32 == 0 and all(len(c)==n for c in cols), "bad fixture")
    beta = {BB:11,KB:3,M:-1,G:7}[p]
    if op == 1:
        z = [[a*b%p for a,b in zip(*cols)]]
    elif op == 2:
        z = list(zip(*[((a*c+beta*b*d)%p,(b*c+a*d)%p) for a,b,c,d in zip(*cols)]))
    elif op == 3:
        z = list(zip(*[((a*d+beta*(b*f+c*e))%p,(a*e+b*d+beta*c*f)%p,(a*f+b*e+c*d)%p)
                       for a,b,c,d,e,f in zip(*cols)]))
    elif op == 4 and p != M:
        z = list(zip(*[((a*e+beta*(b*h+c*g+d*f))%p,(b*e+a*f+beta*(c*h+d*g))%p,
                       (a*g+b*f+c*e+beta*d*h)%p,(d*e+c*f+b*g+a*h)%p)
                       for a,b,c,d,e,f,g,h in zip(*cols)]))
    elif op == 4:
        # Expand as a bilinear form, without a tower multiplication routine.
        z = list(zip(*[((a*e-b*f+c*(2*g-h)-d*(g+2*h))%p,
                        (a*f+b*e+c*(g+2*h)+d*(2*g-h))%p,
                        (a*g-b*h+c*e-d*f)%p,(a*h+b*g+c*f+d*e)%p)
                       for a,b,c,d,e,f,g,h in zip(*cols)]))
    elif op == 5:
        z = [[(a*e+b*f+c*g+d*h)%p for a,b,c,d,e,f,g,h in zip(*cols)]]
    else:
        z = [[pow(a,-1,p) if a else 0 for a in cols[0]]]
    wire(p,op,n,cols,z)


def vectors(p,op):
    arity = 1 if op==6 else 8 if op==5 else 2*op
    # Generate the entire six-symbol Cartesian product in column-major chunks.
    m = 6**arity
    for start in range(0,m,65536):
        n = min(m-start,65536)
        pad = (-n)%32
        cols = []
        for j in range(arity):
            step = 6**j
            if 6*step <= 65536:
                pat = [x for x in edges(p) for _ in range(step)]
                col = (pat*((start%len(pat)+n)//len(pat)+1))[start%len(pat):start%len(pat)+n]
            else:
                col = [edges(p)[(k//step)%6] for k in range(start,start+n)]
            cols.append(col+[p-1]*pad)
        vector_test(p,op,cols)
    # Additional structured probes target actual *encoded* signed extremes.
    if p in (BB,KB):
        slope = 12 if p==BB else 3
        hot = [p//2,-(p//2)]
        for q in range(-6,7):
            x = (q*2**31-2**30)//slope
            hot.extend(k for k in (x-1,x,x+1) if abs(k)<=p//2)
        hot = [k*pow(R,-1,p)%p for k in hot]
    elif p==G:
        hot = [p-1,p-2,R-1,R,R+1,2**52-1,2**52,2**63,2**64-2**52-1]
    else:
        hot = [p//2,p//2+1,p-1,0]
    extra = []
    for j in range(arity):
        extra.append([hot[(i if j<arity//2 else i//len(hot))%len(hot)] for i in range(2048)]
                     +[hot[(i>>j)&1] for i in range(256)])
    vector_test(p,op,extra)
    vector_test(p,op,[randoms(p,100000) for _ in range(arity)])
    print("vectors",p,op,"cartesian",m,"stress",2304,"PRNG",100000,"PASS",flush=True)


def dif(a,p,omega):
    # Descending Gentleman-Sande split, natural inputs, bit-reversed frequencies.
    n = len(a)
    stride = n//2
    while stride:
        w = [1]
        for _ in range(1,stride):
            w.append(w[-1]*omega%p)
        for i in range(0,n,2*stride):
            for j in range(i,i+stride):
                x,y = a[j],a[j+stride]
                a[j],a[j+stride] = (x+y)%p,(x-y)*w[j-i]%p
        omega = omega*omega%p
        stride //= 2
    return a


def cmul(x,y):
    a,b = x
    c,d = y
    return (a*c-b*d)%M,(a*d+b*c)%M


def cpow(x,e):
    z = (1,0)
    while e:
        if e%2:
            z = cmul(z,x)
        x = cmul(x,x)
        e //= 2
    return z


def complex_dif(a,omega):
    n = len(a)
    s = n//2
    while s:
        w = [(1,0)]
        for _ in range(1,s):
            w.append(cmul(w[-1],omega))
        for i in range(0,n,2*s):
            for j in range(i,i+s):
                x,y = a[j]
                u,v = a[j+s]
                a[j] = ((x+u)%M,(y+v)%M)
                a[j+s] = cmul((x-u,y-v),w[j-i])
        omega = cmul(omega,omega)
        s //= 2
    return a


def ntt(p,k):
    n = 1<<k
    rev = [int(f"{i:0{k}b}"[::-1],2) for i in range(n)]
    if p == M:
        w = cpow((2,1),(p*p-1)//n)
        need(cpow(w,n//2)==(p-1,0) and cpow(w,n//8)==(32768,32768),"M roots")
        x = randoms(p,2*n)
        y = complex_dif(list(zip(x[::2],x[1::2])),w)
        wire(p,8,n,[x],[[z for j in rev for z in y[j]]])
        # A constant spectrum fixture tests the upper endpoint of both components.
        wire(p,8,n,[[p-1]*(2*n)],[[p-n,p-n]+[0]*(2*n-2)])
    else:
        w = pow(31 if p==BB else 3,(p-1)//n,p)
        need(pow(w,n//2,p)==p-1,"Bear roots")
        x = randoms(p,n)
        y = dif(x.copy(),p,w)
        wire(p,8,n,[x],[[y[j] for j in rev]])
        wire(p,8,n,[[p-1]*n],[[p-n]+[0]*(n-1)])
    print("NTT",p,n,"random + all max PASS",flush=True)


def pqc(p):
    g,b = (17,7) if p==3329 else (1753,8)
    n = 1<<b
    need(pow(g,n,p)==p-1,"odd roots")
    twist = [pow(g,j,p) for j in range(n)]
    polys = [[x]*256 for x in edges(p)]
    polys += [[edges(p)[(k+i)%6] for i in range(256)] for k in range(26)]
    polys += [randoms(p,256) for _ in range(416)]
    output = []
    for poly in polys:
        # Twist and perform an ordinary cyclic DFT per parity class.
        cols = [dif([x*t%p for x,t in zip(poly[j::256//n],twist)],p,g*g%p)
                for j in range(256//n)]
        output.extend(itertools.chain.from_iterable(zip(*cols)))
    wire(p,9,len(polys),polys,[output])
    print("PQC",p,len(polys),"polynomials including",416*256,"PRNG coefficients PASS",flush=True)


def fri(p,k):
    n = 1<<(k-2)
    gen = 31 if p==BB else 3
    omega = pow(gen,(p-1)//(4*n),p)
    delta = pow(omega,-1,p)
    j = pow(delta,n,p)
    inv = pow(4,-1,p)
    for trial in range(3):
        if trial == 0:
            x = [[edges(p)[(i//6**m)%6] for i in range(n)] for m in range(4)]
        else:
            x = [randoms(p,n) for _ in range(4)]
        y = []
        r = 123456789
        for a,b,c,d in zip(*x):
            # Evaluate the interpolating polynomial by Horner at alpha/x.
            t = a-c-j*(b-d)
            t = (r*t+a-b+c-d)%p
            t = (r*t+a-c+j*(b-d))%p
            y.append((r*t+a+b+c+d)*inv%p)
            r = r*delta%p
        for op in (7,10):
            wire(p,op,n,x,[y])
    print("FRI",p,n*4,"edge + two random, preweighted and full PASS",flush=True)


def prior_checks():
    """Small exact comparisons of arithmetic contracts, no upstream timing claim."""
    for p,bits,alpha in ((3329,16,3),(8380417,32,8)):
        width = 1<<bits
        need(p<width>>(alpha+1), "Plantard modulus")
        for a,b in itertools.product(edges(p),repeat=2):
            # Seiler signed Montgomery, absorb R into the root.
            t = a*(b*width%p)
            m = (t*pow(p,-1,width)+width//2)%width-width//2
            mont = t//width-m*p//width
            # Huang et al. Algorithm 10, absorb -R^2 into the root.
            t = a*((-b*width**2)%p)
            y = (t*pow(p,-1,width**2)+width**2//2)%width**2-width**2//2
            plantard = ((y//width+2**alpha)*p)//width
            need(mont%p == plantard%p == a*b%p,"PQC scaling")
    print("N0 Seiler / improved Plantard on both q, scaling agreement. N1 native schedules.")
    for p in (BB,KB,M):
        width = 1<<64
        # Harvey Algorithm 3. Inputs can be redundant and the root is public.
        for a,b,w in itertools.product((0,p-1,p,2*p-1),(0,p-1,p,2*p-1),edges(p)[1:]):
            u = (a+b)%(2*p)
            t = a-b+2*p
            v = (t*w-t*(w*width//p)//width*p)%width
            need(0<=v<2*p and (u-a-b)%p==0 and (v-w*(a-b))%p==0, "Harvey")
    print("N0 Harvey redundant Shoup range at word size 64, inapplicable directly at 32 bits.")
    for p,beta in ((BB,11),(KB,3),(G,7)):
        need(pow(beta,p//2,p)==p-1, "p3 extension")
    need(pow(5,M//2,M)==M-1,"p3 QM31")
    print("N0 Plonky3 p3-baby-bear and p3-koala-bear use the same quartics and delayed dots.")
    print("N0 p3-mersenne-31 tower agrees. N0 p3-goldilocks quadratic agrees, cubic basis differs.")
    print("N1 centered twist and IFMA schedules. No N2 or upstream timing claim.")


def main():
    need(sys.byteorder=="little" and array.array("I").itemsize==4 and array.array("Q").itemsize==8,"wire ABI")
    bounds()
    prior_checks()
    print("integer bounds PASS")
    print("seed", SEED, "binary SHA256", hashlib.sha256(BIN.read_bytes()).hexdigest(),flush=True)
    for p in (BB,KB,M,G):
        for op in ((2,4,5,6) if p in (BB,KB) else (1,2,4) if p==M else (1,2,3,4)):
            vectors(p,op)
    for p in (3329,8380417):
        pqc(p)
    for p in (BB,KB,M):
        for k in (12,16,18):
            if p!=M:
                fri(p,k)
            ntt(p,k)
    print("wire transcript SHA256", digest.hexdigest())
    print("PASS")


if __name__ == "__main__":
    main()
