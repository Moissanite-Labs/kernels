"""Independent rational and integer oracles. Nothing here supplies model features."""
from fractions import Fraction as F
from itertools import permutations, product

import torch

from groups import S4Words, TetraWords


class _Mismatch(ValueError):
    pass


def _check(ok, why):
    if not ok:
        raise _Mismatch(why)


def _reject(test, expected):
    """Require the intended failure, never count a random exception as detection."""
    try:
        test()
    except _Mismatch as exc:
        if str(exc) == expected:
            return True
        raise
    raise _Mismatch(f"undetected corruption in {expected}")


def _matrix(rho, q, r):
    return r*rho**2, r*q, rho**2, q+r


def _multiply(x, y):
    a, b, c, d = x
    e, f, g, h = y
    return a*e+b*g, a*f+b*h, c*e+d*g, c*f+d*h


def _project(x):
    scale = max(x)
    return tuple(t/scale for t in x)


def _action(m, p):
    a, b, c, d = m
    return (a*p + b)/(c*p + d)


def _riccati(matrix=_matrix, multiply=_multiply):
    """Projective representatives have max entry one, including the identity."""
    samples = ((F(1), F(1, 5), F(2)), (F(3, 4), F(5, 7), F(1, 9)),
               (F(9, 10), F(1, 20), F(4, 9)), (F(193, 200), F(1, 25), F(3, 8)))
    maps = [_project(matrix(*s)) for s in samples]
    identity = (F(1), F(0), F(0), F(1))

    def after(earlier, later):
        return _project(multiply(later, earlier))

    for m in maps:
        _check(after(identity, m) == after(m, identity) == m, "projective identity")
        _check(m[0]*m[3] > m[1]*m[2], "projective determinant")

    for i, j, k in product(range(len(maps)), repeat=3):
        x, y, z = maps[i], maps[j], maps[k]
        _check(after(x, after(y, z)) == after(after(x, y), z), "projective associativity")
        for p0 in (F(0), F(2, 7), F(15)):
            p, prefix = p0, identity
            for t, idx in enumerate((i, j, k)):
                rho, q, r = samples[idx]
                v = rho**2*p + q
                beta = v/(v+r)
                p = (1-beta)*v
                prefix = after(prefix, maps[idx])
                _check(_action(prefix, p0) == p == r*beta,
                       "Riccati order" if t else "Riccati matrix")
    return dict(triples=len(maps)**3, initial_variances=3, exact_prefixes=9*len(maps)**3)


def _mul(a, b):
    w, x, y, z = a
    u, i, j, k = b
    return (w*u-x*i-y*j-z*k, w*i+x*u+y*k-z*j,
            w*j-x*k+y*u+z*i, w*k+x*j-y*i+z*u)


def _neg(q):
    return tuple(-x for x in q)


def _ad(q, vec, eps=F(0)):
    # q stands for the unit lift q/sqrt(n). Clearing n leaves only rationals,
    # also for the twelve pi/2 and edge-axis representatives with n = 2.
    n = sum(x*x for x in q)
    w, x, y, z = q
    result = _mul(_mul(q, (0, *vec)), (w, -x, -y, -z))
    _check(result[0] == 0, "imaginary subspace")
    return tuple(x/(n*(1+eps)) for x in result[1:])


def _cover(elements, ad=_ad):
    basis = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    rotations = set()
    for q in elements:
        for eps in (F(0), F(1, 10**6)):
            rot = tuple(ad(q, v, eps) for v in basis)
            _check(rot == tuple(ad(_neg(q), v, eps) for v in basis), "cover sign")
            if not eps:
                rotations.add(rot)
    _check(len(rotations)*2 == len(set(elements)) == len(elements), "double cover size")
    return dict(signed_lifts=len(elements), rotations=len(rotations))


def _bad_sign(q, v, eps):
    value = _ad(q, v, eps)
    return _neg(value) if next(t for t in q if t) < 0 else value


def _permutation(q):
    lines = [(1, *t) for t in product((-1, 1), repeat=2)]
    rotated = [_ad(q, line) for line in lines]
    return tuple(lines.index(x if x[0] > 0 else _neg(x)) for x in rotated)


def _exact_groups(s4, tetra):
    # Every nonzero coordinate in a given lift has the same magnitude.
    # For S4, primitive integer coordinates avoid approximating sqrt(2).
    lifts = [tuple(map(F, row)) for row in s4.atoms.sign().int().tolist()]
    signed = [tuple(map(F, row)) for row in tetra.atoms.tolist()]
    octa = lifts + [_neg(q) for q in lifts]
    _check(len(signed) == 24 and len(octa) == 48, "lift count")
    _check(all(sum(t*t for t in q) == 1 for q in signed), "tetrahedral unit norm")
    perms = [_permutation(q) for q in lifts]
    _check(perms == list(permutations(range(4))), "S4 lift convention")
    directions = s4.atoms.double().sign()
    _check(torch.equal((directions / directions.norm(dim=-1, keepdim=True)).float(), s4.atoms),
           "unit lift encoding")
    for i, j in product(range(24), repeat=2):
        comp = tuple(perms[i][k] for k in perms[j])
        _check(_permutation(_mul(lifts[i], lifts[j])) == comp == perms[int(s4.table[i, j])],
               "S4 product")
        _check(_mul(signed[i], signed[j]) == signed[int(tetra.table[i, j])], "2T product")
    return dict(binary_tetrahedral=_cover(signed), binary_octahedral=_cover(octa),
                S4_pairs=576, tetra_pairs=576), _reject(lambda: _cover(octa, _bad_sign), "cover sign")


def _predict(inputs, atoms, quotient):
    """Ordered Hamilton tree in bounded integers without a label lookup per step."""
    q = inputs.sign().to(torch.int32)
    while q.size(1) > 1:
        a, b = q[:, ::2].unbind(-1), q[:, 1::2].unbind(-1)
        p = torch.stack(_mul(a, b), -1)
        scale = p.abs().amax(-1, keepdim=True)
        _check(bool((scale > 0).all() and ((p == 0) | (p.abs() == scale)).all()),
               "nonprimitive product")
        # Divide by the exact common positive magnitude, retaining the SU(2) sign.
        q = p.sign()
    ref = atoms.sign().int().unsqueeze(0)
    hits = (q == ref).all(-1)
    if quotient:
        hits |= (q == -ref).all(-1)
    _check(bool((hits.sum(1) == 1).all()), "ambiguous prediction")
    return hits.long().argmax(1)


def _oracle(words, quotient):
    rows = {}
    for n in (256, 1024):
        x, null, y = words.test(811 + 20000 + 10*n, n, "cpu")
        pred = _predict(x, words.atoms, quotient)
        other = _predict(null, words.atoms, quotient)
        _check(torch.equal(pred, y) and y.numel() == 576, "ordered word product")
        _check(torch.equal((24*y + other).sort().values, torch.arange(576)), "crossed null")
        rows[str(n)] = dict(correct=int((pred == y).sum()), null_correct=int((other == y).sum()),
                            examples=len(y))
    return rows


def exact_checks():
    s4, tetra = S4Words(), TetraWords()
    groups, bad_sign = _exact_groups(s4, tetra)

    def bad_matrix(rho, q, r):
        a, b, c, d = _matrix(rho, q, r)
        return a, b, c, d+r

    corruption = dict(sign=bad_sign,
                      order=_reject(lambda: _riccati(multiply=lambda a, b: _multiply(b, a)),
                                    "Riccati order"),
                      matrix=_reject(lambda: _riccati(matrix=bad_matrix), "Riccati matrix"))
    return dict(riccati=_riccati(), groups=groups, rejected=corruption,
                known_rotation_only={"S4": _oracle(s4, True), "2T": _oracle(tetra, False)})
