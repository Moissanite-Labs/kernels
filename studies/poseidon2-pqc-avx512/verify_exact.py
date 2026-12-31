"""Offline exact verifier. Run with Python -I -B, with or without -O."""
from array import array
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import audit
import params
import poly_check
import round_check
import pose_bounds


def check(condition, label):
    if not condition:
        raise ArithmeticError(label)


def packed(rows):
    # [batch][coordinate][lane]
    return array('I', (v for a in range(0, len(rows), 16)
                       for col in zip(*rows[a:a+16]) for v in col))


def compare(fn, profile, src, expected, label, n=None):
    source = (ct.c_uint32 * len(src)).from_buffer_copy(src)
    target = (ct.c_uint32 * len(expected))()
    tail = () if n is None else (n,)
    for variant in range(3):
        ct.memset(target, 0xff, ct.sizeof(target))
        fn(profile, variant, target, source, *tail)
        check(bytes(source) == src.tobytes(), (label, variant, "modified input"))
        if bytes(target) != expected.tobytes():
            i = next(i for i, x in enumerate(target) if x != expected[i])
            raise ArithmeticError((label, variant, i, target[i], expected[i]))


def pose_tests(lib):
    digest = sha256()
    random_count = 10016
    ptr = ct.POINTER(ct.c_uint32)
    for fn in (lib.pose_single, lib.pose_batch, lib.pose_layer):
        fn.argtypes = [ct.c_uint, ct.c_uint, ptr, ptr] + ([] if fn is lib.pose_single else [ct.c_size_t])
        fn.restype = None
    for i, cfg in enumerate(params.load()):
        p, t, name = cfg["p"], cfg["t"], cfg["name"]
        seed = 520000+i
        rng = Random(seed)
        edge = [0, 1, p-1, p-2, p//2, p//2+1, 2**30, 2**30-1]
        rows = [cfg["kat_in"]] + [[x]*t for x in edge]
        rows += [[(p-1 if j == k else 0) for j in range(t)] for k in range(t)]
        rows += [[rng.choice(edge) for _ in range(t)] for _ in range(64-len(rows))]
        rows += [[rng.randrange(p) for _ in range(t)] for _ in range(random_count)]
        ref = [params.permute(cfg, row) for row in rows]
        for j in (0, 1, 3, 8, 63, 64, len(rows)-1):
            compare(lib.pose_single, i, array("I", rows[j]), array("I", ref[j]), (name, "single", j))
        src, dst = packed(rows), packed(ref)
        digest.update(src)
        digest.update(dst)
        compare(lib.pose_batch, i, src, dst, (name, "batch"), len(rows))
        pairs = [row[:16] for row in rows[:128]]
        leaves = array("I", (x for row in pairs for x in row))
        parents = array("I", (x for row in pairs
                              for x in params.permute(cfg, row+[0]*(t-16))[:8]))
        compare(lib.pose_layer, i, leaves, parents, (name, "layer"), len(pairs))
        digest.update(parents)
        print(f"{name} seed={seed} scalar/eager/delayed PASS random={random_count} "
              f"edge+KAT=64 parents=128 single=7")
    print("Poseidon2 transcript SHA256", digest.hexdigest())


def main():
    lib = ct.CDLL(str(ROOT/"libposeidon2_pqc.so"))
    check(sys.byteorder == "little" and array('I').itemsize == 4, "wire format")
    params.verify()
    for cfg in params.load():
        pose_bounds.verify(cfg)
    pose_tests(lib)
    poly_check.verify(lib)
    round_check.verify(lib)
    rows = audit.audit(ROOT/"libposeidon2_pqc.so")
    print(f"objdump PASS {len(rows)} symbols, 14 stackless Poseidon2 SIMD bodies, "
          "14 fixed-trace SIMD rounding bodies, 8 SIMD PolyVec control checks")
    print("Exact checks PASS")


if __name__ == "__main__":
    main()
