#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build one-fault C libraries, then require a specific oracle rejection for each."""
from pathlib import Path
import argparse
import os
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "build" / "e8-mutants"
# Keep changes in range so a crash or compile failure never qualifies as a kill.
MUTATIONS = [
    ("orbit", "v[j] = (uint8_t)(a + 8)", "v[j] = (uint8_t)(a + 10)", "LUT ranks"),
    ("pack", "buf |= (uint32_t)ids[i]", "buf |= (uint32_t)(ids[i]^1)", "packing"),
    ("padding", "row[stride-1] >> tail", "row[stride-1] >> 8", "accepted high padding"),
    ("capacity", "w->count > escapes", "w->count > escapes+1", "accepted truncated buffer"),
    ("coo-order", "w->coo[z-1].pos >= e.pos", "w->coo[z-1].pos > e.pos", "accepted COO position"),
    ("boundary", "w->coo[mid].pos < pos", "w->coo[mid].pos <= pos", "bit mismatch"),
    ("correction", "out[i] += delta", "out[i] -= delta", "bit mismatch"),
    ("scale", "w->scale[i] * 0x1p-5", "w->scale[i] * 0x1p-6", "bit mismatch"),
    ("bias", "bias += 8*x[j]", "bias += 7*x[j]", "bit mismatch"),
    ("shuffle", "13,14,-1,-1", "13,-1,-1,-1", "bit mismatch"),
    ("shift", "0,7,6,5,4,3,2,1", "0,7,6,5,4,3,2,2", "bit mismatch"),
    ("lookup", "_mm256_setr_epi64x(a,c,d,e)", "_mm256_setr_epi64x(a,c,e,d)", "bit mismatch"),
    ("pair", "madd256(c, x+32)", "madd256(c, x+31)", "bit mismatch"),
    ("unroll", "acc, acc2);", "acc, _mm512_slli_epi32(acc2,1));", "bit mismatch"),
    ("tail", "sum += v[j]*x[i+j]", "sum -= v[j]*x[i+j]", "bit mismatch"),
]


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    src = {f: (ROOT / "cpu/e8" / f).read_text() for f in ("gemv.c", "simd.h")}
    for name, old, new, _ in MUTATIONS:
        if old == new or sum(s.count(old) for s in src.values()) != 1:
            raise ValueError(f"stale mutation {name}")
        for f, s in src.items():
            (DEST / f).write_text(s.replace(old, new))
        cmd = shlex.split(os.environ.get("CC", "cc"))
        subprocess.run(cmd + ["-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                              "-fPIC", "-shared", "-fopenmp", "-Iinclude",
                              DEST / "gemv.c", "-o", DEST / f"{name}.so"], cwd=ROOT, check=True)


def test():
    flags = ["-I", "-B"]
    if sys.flags.optimize:
        flags.append("-O")
    if "error" in sys.warnoptions:
        flags.extend(["-W", "error"])
    for name, _, _, reason in MUTATIONS:
        cmd = [sys.executable, *flags, ROOT / "verify/e8_oracle.py", DEST / f"{name}.so", "--all"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 1 or f"RuntimeError: {reason}" not in p.stderr:
            raise RuntimeError(f"uncaught or unexpected fault {name}\n{p.stdout}\n{p.stderr}")
    print(f"C mutants killed={len(MUTATIONS)}/{len(MUTATIONS)}",
          ",".join(m[0] for m in MUTATIONS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    if parser.parse_args().build:
        build()
    else:
        test()
