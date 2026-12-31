"""Canonical Poseidon2 fixtures and an independent exact field oracle.

The normal verification path needs only params.json and the standard library.
To reproduce params.json from the pinned Plonky3 checkout, run
python3 -I -B params.py --export CHECKOUT > fresh.json
and compare with the checked-in file. This optional path checks the source
bytes before running the upstream reference in the supplied checkout.
"""
import hashlib
import json
import math
import re
import runpy
import sys
from itertools import combinations
from pathlib import Path

COMMIT = "0d803737b681774186cd283b1fd2d8e493655c82"
PINNED = {
    "baby-bear/src/poseidon2.rs": "94dd94e267e66922104010624f42ba7836805dc2fafe7482d684cd2e042a7327",
    "koala-bear/src/poseidon2.rs": "24b781a20423b1523bb3c0bcc8f4939b116765333289dda662177ab2f68cd380",
    "mersenne-31/src/poseidon2.rs": "4331699e2e66f67145bdd29965cf8119e947747f7ce6e33ed6ea9e1fa9be2720",
    "poseidon2/generate_constants.py": "32012fdac5fd92e63a6c77fb323987084b4f5d63989eb6715d61fc7a56154b06",
    "poseidon2/src/external.rs": "2b9dac5ac16121420785de68d5becb9e4105f32af3b50fe9e0831da564496e09",
}
BB, KB, M31 = 2013265921, 2130706433, 2147483647
SPECS = (
    ("bb16", BB, 16, 7, 13),
    ("bb24", BB, 24, 7, 20),   # Requested profile, distinct from the default.
    ("kb16", KB, 16, 3, 20),
    ("kb24", KB, 24, 3, 23),
    ("m31_16", M31, 16, 5, 14),
    ("m31_24", M31, 24, 5, 22),
    ("bb24_p3", BB, 24, 7, 21),
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def export(checkout):
    for file, digest in PINNED.items():
        require(hashlib.sha256((checkout / file).read_bytes()).hexdigest() == digest,
                f"Expected Plonky3 {COMMIT} for {file}")
    generator = runpy.run_path(str(checkout / "poseidon2/generate_constants.py"))
    profiles = []
    for name, p, t, alpha, rp in SPECS:
        crate = {BB: "baby-bear", KB: "koala-bear", M31: "mersenne-31"}[p]
        field = crate.replace("-", "")
        src = (checkout / crate / "src/poseidon2.rs").read_text(encoding="utf-8")
        diag = generator["default_internal_diagonal"](field, t, p)
        stream = generator["GrainLFSR"](31, t, 8, rp)
        first, internal, last = generator["generate_round_constants_poseidon2"](
            stream, p, 31, t, 8, rp)
        if name == "bb24":
            # The requested round count has no matching Rust default.
            kat_in = list(range(t))
            kat_out = generator["poseidon2_permutation"](
                kat_in, generator["generate_external_matrix"](t, p), diag,
                first, internal, last, alpha, p, t)
        else:
            # Compare the generated constants with all Rust literals. The
            # default Rust examples are distinct from the random-key tests.
            for section, values in (("EXTERNAL_INITIAL", sum(first, [])),
                                    ("INTERNAL", internal), ("EXTERNAL_FINAL", sum(last, []))):
                label = f"pub const {field.upper()}_POSEIDON2_RC_{t}_{section}:"
                literals = src.split(label)[1].split("=", 1)[1].split(";", 1)[0]
                require([int(n, 16) for n in re.findall(r"0x[0-9a-fA-F]+", literals)] == values,
                        f"{name} {section} differs from Rust")
            body = src.split(f"fn test_default_{field}_poseidon2_width_{t}()")[1].split("}", 1)[0]
            arrays = re.findall(r"::new_array\(\[(.*?)\]\)", body, re.DOTALL)
            kat_in, kat_out = [[int(x, 0) % p for x in a.split(",") if x.strip()] for a in arrays]
        profiles.append(dict(name=name, p=p, t=t, alpha=alpha, rp=rp, diag=diag,
                             external=first + last, internal=internal, kat_in=kat_in, kat_out=kat_out))
    # One field vector per line, including the eight external RC rows.
    payload = json.dumps(profiles, indent=2)
    return re.sub(r"\[\s*\d+(?:,\s*\d+)+\s*\]",
                  lambda m: json.dumps(json.loads(m[0])), payload)


def load():
    raw = Path(__file__).with_name("params.json").read_bytes()
    expected = "7939030be9cf91672b6b9cee2d4a7884800b18f5a4f747431a04a2304fa61e7a"
    require(hashlib.sha256(raw).hexdigest() == expected, "params.json differs from pinned export")
    return json.loads(raw)


def external(x, p):
    """Ordinary integer MDSMat4 dot products, then outer block summation."""
    rows = []
    for i in range(0, len(x), 4):
        a, b, c, d = x[i:i+4]
        rows.extend((2*a + 3*b + c + d,
                     a + 2*b + 3*c + d,
                     a + b + 2*c + 3*d,
                     3*a + b + c + 2*d))
    totals = [sum(rows[j::4]) for j in range(4)]
    return [(v + totals[i % 4]) % p for i, v in enumerate(rows)]


def permute(cfg, state):
    """Independent big-integer permutation of one canonical state."""
    p, t, alpha = cfg["p"], cfg["t"], cfg["alpha"]
    diag, constants = cfg["diag"], cfg["external"]
    require(len(state) == t, "Incorrect Poseidon2 state length")
    x = external(state, p)
    for round_number, row in enumerate(constants):
        if round_number == 4:
            for c in cfg["internal"]:
                x[0] = pow(x[0] + c, alpha, p)
                total = sum(x)
                x = [(total + d*v) % p for d, v in zip(diag, x)]
        x = external([pow(v + c, alpha, p) for v, c in zip(x, row)], p)
    return x


def grain(p, t, rp):
    """Grain self-shrinking bits from a packed 80-bit shift register."""
    state = int(f"010000{31:012b}{t:012b}{8:010b}{rp:010b}" + "1"*30, 2)
    taps = sum(1 << (79-i) for i in (0, 13, 23, 38, 51, 62))

    def clock():
        nonlocal state
        bit = (state & taps).bit_count() & 1
        state = (state << 1 | bit) & ((1 << 80) - 1)
        return bit

    for _ in range(160):
        clock()
    values = []
    while len(values) < t*8 + rp:
        value = 0
        for _ in range(31):
            while clock() == 0:
                clock()
            value = value*2 + clock()
        if value < p:
            values.append(value)
    return values


def diagonal(p, t):
    """From the Rust field-specific layer schedules. d[0] is always -2."""
    if p == M31:
        shifts = (*range(9), 10, *range(12, 17)) if t == 16 else range(23)
        return [p-2] + [1 << j for j in shifts]
    # Signed exponents encode sign(j) / 2^abs(j).
    tail = {
        (BB, 16): [8, 2, 3, 27, -8, -4, -27],
        (KB, 16): [8, 3, 24, -8, -3, -4, -24],
        (BB, 24): [8, 2, 3, 4, 7, 9, 27, -8, -2, -3, -4, -5, -6, -7, -27],
        (KB, 24): [8, 2, 3, 4, 5, 6, 24, -8, -3, -4, -5, -6, -7, -9, -24],
    }[p, t]
    small = [-2, 1, 2, (p+1)//2, 3, 4, -(p+1)//2, -3, -4]
    powers = [(-1 if j < 0 else 1) * pow(2, -abs(j), p) for j in tail]
    return [v % p for v in small + powers]


def det(matrix, p):
    rows = [list(row) for row in matrix]
    n = len(rows)
    value = 1
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i] % p), None)
        if pivot is None:
            return 0
        if pivot != i:
            rows[i], rows[pivot] = rows[pivot], rows[i]
            value = -value
        value = value * rows[i][i] % p
        inverse = pow(rows[i][i], -1, p)
        for j in range(i+1, n):
            factor = rows[j][i] * inverse % p
            rows[j] = [(a - factor*b) % p for a, b in zip(rows[j], rows[i])]
    return value


def minor(matrix, rr, cc, p):
    return det([[matrix[i][j] for j in cc] for i in rr], p)


def matrices(p, t, diag):
    first = (2, 3, 1, 1)
    block = [[first[(j-i) % 4] for j in range(4)] for i in range(4)]
    for k in range(1, 5):
        for rr in combinations(range(4), k):
            for cc in combinations(range(4), k):
                require(minor(block, rr, cc, p), f"Singular M4 minor {rr}, {cc}")
    me = [[(1 + (i//4 == j//4))*block[i % 4][j % 4] for j in range(t)] for i in range(t)]
    mi = [[1 + (i == j)*diag[i] for j in range(t)] for i in range(t)]
    for j in range(t):
        unit = [int(i == j) for i in range(t)]
        require(external(unit, p) == [row[j] for row in me], "External orientation")
    # Compare elimination with Kronecker and rank-one determinant identities.
    de, di = det(me, p), det(mi, p)
    m = t//4
    require(de and de == pow(m+1, 4, p) * pow(det(block, p), m, p) % p, "M_E determinant")
    require(di and di == math.prod(diag) * (1 + sum(pow(v, -1, p) for v in diag)) % p,
            "M_I determinant")
    require(minor(me, [0, 4], [8, 12], p) == minor(mi, [0, 4], [8, 12], p) == 0,
            "Expected zero 2x2 minors in full-width matrices")
    return de, di


def verify():
    profiles = load()
    require(len(profiles) == len(SPECS), "Poseidon2 profile count")
    for cfg, spec in zip(profiles, SPECS):
        name, p, t, alpha, rp = spec
        require(tuple(cfg[k] for k in ("name", "p", "t", "alpha", "rp")) == spec, name)
        require(all(p % i for i in range(2, math.isqrt(p)+1)), "Prime field")
        require(math.gcd(alpha, p-1) == 1, "Invalid S-box")
        require(cfg["diag"] == diagonal(p, t), f"{name} diagonal mismatch")
        rows = cfg["external"]
        require(len(rows) == 8 and all(len(row) == t for row in rows), f"{name} RC shape")
        sequence = sum(rows[:4], []) + cfg["internal"] + sum(rows[4:], [])
        require(grain(p, t, rp) == sequence, f"{name} round constants")
        de, di = matrices(p, t, cfg["diag"])
        require(permute(cfg, cfg["kat_in"]) == cfg["kat_out"], f"{name} known answer")
        source = "custom" if name == "bb24" else "Plonky3"
        print(f"{name} {source} KAT PASS Grain={len(sequence)} M4=69/69 nonzero minors "
              f"det(M_E)={de} det(M_I)={di} full layers invertible, non-MDS")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--export":
        print(export(Path(sys.argv[2])))
    elif len(sys.argv) == 1:
        verify()
    else:
        raise SystemExit("Usage: params.py [--export CHECKOUT]")
