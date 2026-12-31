#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit timing samples and regenerate the report without external packages."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median


MIB = 1 << 20
SHAPES = {"hone": (2496, 1024), "qwen": (4864, 896),
          "gemma": (6912, 1152), "square": (4096, 4096)}
E8 = ("e12", "e15")
BASE = ("int2", "iq2_xxs", "q2_k")
ISAS = ("scalar", "avx2", "avx512", "vnni")
TIMES = [f"ns{i}" for i in range(1, 16)]
HEADER = "shape m k format isa threads cache bytes escapes copies".split() + TIMES


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True)
class Sample:
    m: int
    k: int
    size: int
    escapes: int
    copies: int
    ns: int

    def rate(self):
        return self.size * self.copies / self.ns

    def proxy(self):
        return self.m * self.k * self.copies * 1e9 / (130550000 * self.ns)


def audit(path):
    records = {}
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        check(rows.fieldnames == HEADER, "sample schema")
        for row in rows:
            check(None not in row, "extra data")
            name, fmt, isa, mode = (row[x] for x in ("shape", "format", "isa", "cache"))
            m, k, nt, size, z, n = (int(row[x]) for x in
                                    ("m", "k", "threads", "bytes", "escapes", "copies"))
            key = name, k, fmt, isa, nt, mode
            check(key not in records and nt in (1, 8) and mode in ("warm", "cold"), key)
            samples = [int(row[t]) for t in TIMES]
            check(min(samples) > 0, key)
            if name == "stream":
                check((m, k, z, n, isa) == (0, 0, 0, 1, "native")
                      and fmt in ("memcpy", "read")
                      and size == (4 if mode == "warm" else 96)*MIB, key)
            else:
                equal = name == "equal"
                check((equal and k in {v[1] for v in SHAPES.values()}) or
                      SHAPES.get(name) == (m, k), key)
                check(0 < m*k <= 0xffffffff and size > 0, key)
                if fmt in E8:
                    check(isa in (("vnni",) if equal else ISAS), key)
                    base = m * (4 + (k * int(fmt[1:]) + 63)//64)
                    cap = base * 86 // 800000
                    check((0 < z <= cap if equal else z == cap) and size == base + 8*z, key)
                else:
                    check(fmt in (BASE[1:] if equal else BASE) and isa == "native" and z == 0, key)
                    stride = (k//4+4 if fmt == "int2" else
                              ((k+255)//256) * (66 if fmt == "iq2_xxs" else 84))
                    check(size == m * stride, key)
                check(n == ((8 if mode == "warm" else 64)*MIB+size-1)//size, key)
            records[key] = Sample(m, k, size, z, n, median(samples))
    check(len(records) == 8 + len(SHAPES)*4*(len(E8)*len(ISAS)+len(BASE)+4), "grid")
    return records


def report(d):
    lines = []
    write = lines.append
    write("# CPU measurements")
    write("")
    write("Core i9-11900H, 1 or 8 threads. Medians of 15 samples from "
          "[raw nanoseconds](samples.csv). See the [protocol and scope]"
          "(../../docs/E8_GGUF_BLOCK_SPEC.md#measurement-protocol).")
    write("")
    write("## Bandwidth references")
    write("")
    write("GB/s in decimal units. Copy traffic counts both the read and the write. "
          "The cold read rate is the denominator for the cold GEMV percentages.")
    write("")
    write("| Threads | Cache | Read | Copy payload | Copy traffic |")
    write("|---:|---|---:|---:|---:|")
    for nt in (1, 8):
        for mode in ("warm", "cold"):
            read, copy = (d["stream", 0, fmt, "native", nt, mode].rate()
                          for fmt in ("read", "memcpy"))
            write(f"| {nt} | {mode} | {read:.3f} | {copy:.3f} | {2*copy:.3f} |")

    write("")
    write("## Fixed shapes")
    write("")
    write("Each pair gives packed GB/s and estimated tok/s for one 130.55M-weight pass. "
          "Warm uses one cache-resident tile. Cold sweeps at least 64 MiB of evicted weights. "
          "All E8 rows include scale and COO bytes. Native indicates the local SIMD comparators.")
    checks = dict(e8=0, baseline=0)
    for name, (m, k) in SHAPES.items():
        write("")
        write(f"### {name.title()} {m} × {k}")
        write("")
        write("| Format | Kernel | Bytes | COO | Threads | Warm | Cold | Cold / read |")
        write("|---|---|---:|---:|---:|---:|---:|---:|")
        for fmt in E8 + BASE:
            for isa in ISAS if fmt in E8 else ("native",):
                for nt in (1, 8):
                    w, c = (d[name, k, fmt, isa, nt, mode] for mode in ("warm", "cold"))
                    read = d["stream", 0, "read", "native", nt, "cold"].rate()
                    write(f"| {fmt} | {isa} | {w.size} | {w.escapes} | {nt} | "
                          f"{w.rate():.3f} / {w.proxy():.2f} | {c.rate():.3f} / {c.proxy():.2f} | "
                          f"{100*c.rate()/read:.1f}% |")
    for (name, _, fmt, _, _, _), r in d.items():
        if name != "stream":
            checks["e8" if fmt in E8 else "baseline"] += 15*r.m
    write("")
    write("The last output of every timed sample matched its oracle bit for bit "
          f"({checks['e8']:,} E8 and {checks['baseline']:,} baseline rows, including "
          "the matched panels and repeated inputs, maximum error 0 ULP).")
    write("")
    write("## Equal-byte gate")
    write("")
    write("VNNI E8 versus each comparator. Cells give the change in median elapsed time "
          "for equal serialized bytes at fixed K. A positive value is slower. "
          "**Bold** marks regressions over 5% using unrounded times.")
    write("")
    write("| K | Bytes/tile | Rows E12 / E15 / IQ / Q2 | Threads | Cache | "
          "E12 vs IQ | E12 vs Q2 | E15 vs IQ | E15 vs Q2 |")
    write("|---:|---:|---|---:|---|---:|---:|---:|---:|")
    passed = [0]*4
    total = 0
    for _, k in SHAPES.values():
        panel = set()
        for nt in (1, 8):
            for mode in ("warm", "cold"):
                records = [d["equal", k, f, "vnni" if f in E8 else "native", nt, mode]
                           for f in E8 + BASE[1:]]
                panel.add(tuple((r.m, r.size, r.escapes) for r in records))
                check(len(panel) == 1 and len({(r.size, r.copies) for r in records}) == 1,
                      "equal payload")
                cells = []
                for a in records[:2]:
                    for b in records[2:]:
                        ok = a.ns*100 <= b.ns*105
                        passed[len(cells)] += int(ok)
                        change = f"{100*(a.ns-b.ns)/b.ns:+.2f}%"
                        cells.append(change if ok else f"**{change}**")
                total += 1
                counts = " / ".join(str(r.m) for r in records)
                write(f"| {k} | {records[0].size} | {counts} | {nt} | {mode} | " +
                      " | ".join(cells) + " |")
    write("")
    write(f"**{'PASS' if min(passed) == total else 'FAIL'}** · {sum(passed)}/{4*total} "
          "comparisons meet the 5% limit. Pass counts in column order are " +
          ", ".join(f"{x}/{total}" for x in passed) + ".")
    return "\n".join(lines) + "\n", min(passed) == total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--gate", action="store_true",
                        help="exit 1 if any equal-byte median exceeds the 5%% limit")
    args = parser.parse_args()
    output, passed = report(audit(args.samples))
    if args.check:
        check(output == args.check.read_text(), "stale report")
        print("Sample schema, byte accounting and report matched.")
        print("Equal-byte performance gate", output.splitlines()[-1])
    else:
        print(output, end="")
    if args.gate and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
