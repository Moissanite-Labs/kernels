#!/usr/bin/env python3
"""Zero-float oracle for the engram/nvflare hash+HE bounds study.
Independently re-checks every concrete witness in EngramNvflareHashHEBoundsCore.lean.
Pure int arithmetic. Zero floats, zero bare asserts (raises ValueError on failure).
Byte-identical stdout across -I -B, -I -O -B, -I -B -W error.
"""
checks = []
def ck(name, cond):
    if not cond:
        raise ValueError("FAIL: " + name)
    checks.append(name)

# E1 CRT injectivity witness: coprime moduli 3,5 (product 15); u,v in [0,15).
for u in range(15):
    for v in range(15):
        if u % 3 == v % 3 and u % 5 == v % 5:
            ck("crt_%d_%d" % (u, v), u == v)
# E1 forward: equal scalars give equal residues.
for p in (3, 5, 7):
    ck("fwd_%d" % p, (7 % p) == (7 % p))
# E1 separation witness: share one residue, differ on another.
ck("e1_sep", (1 % 3 == 4 % 3) and (1 % 5 != 4 % 5))

def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]
def proj(v, y):
    n = dot(v, v)
    d = dot(v, y)
    return (n * y[0] - v[0] * d, n * y[1] - v[1] * d)

# E5: annihilation, orthogonality, collision, distinct-before.
ck("e5_annihilate", proj((4, 0), (4, 0)) == (0, 0))
ck("e5_orthogonal", dot((4, 0), proj((4, 0), (3, 2))) == 0)
ck("e5_collision", proj((4, 0), (3, 2)) == proj((4, 0), (2, 2)))
ck("e5_distinct", (3, 2) != (2, 2))

# E6: output projection destroys orthogonality.
def matvec(W, z):
    return (W[0] * z[0] + W[1] * z[1], W[2] * z[0] + W[3] * z[1])
ck("e6", dot((1, 0), (0, 1)) == 0 and dot((1, 0), matvec((1, 1, 0, 1), (0, 1))) == 1)

# F4: half-scale rounding sign flip (B=2*Bh, d=3*Bh).
for Bh in (1, 2, 5, 7, 11):
    B = 2 * Bh
    d = 3 * Bh
    ck("f4_%d" % Bh, d - B == Bh and d - 2 * B == -Bh and d - B > 0 and d - 2 * B < 0)

# F2/F3: global intersection empty, partial intersection nonempty.
A = [1, 2, 3]
B = [30, 31, 32, 33]
C = [30, 21, 22, 23, 24]
D = [30, 40, 50, 60, 70, 80]
def inter(a, b):
    return [x for x in a if x in b]
ck("f2_global_empty", inter(inter(inter(A, B), C), D) == [])
ck("f2_partial_nonempty", inter(inter(B, C), D) == [30])
# F3 monotonicity: membership in a larger intersection implies membership in a smaller.
ck("f3_mono", all((x in inter(inter(A, B), C)) <= (x in inter(A, B)) for x in range(40)))

# F6: weighted-average dominance (cross-multiplied, positive denominator).
for wb, H in ((5, 5), (5, 3), (10, 4), (7, 7)):
    ck("f6_ge_%d_%d" % (wb, H), wb + H <= 2 * wb and 2 * H <= wb + H)
for wb, H in ((5, 3), (10, 4)):
    ck("f6_strict_%d_%d" % (wb, H), 2 * H < wb + H)

print("ALL %d ORACLE CHECKS PASSED (0 floats, 0 bare asserts)." % len(checks))
