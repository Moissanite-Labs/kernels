"""Inspect the linked x86-64 binary. Checks target the measured GCC build."""

import csv
import json
from pathlib import Path
import re
import subprocess
import sys

TRIO = ("scalar", "eager", "delayed")
ROUND_CT = ["round_power2", "round_norm"] + [
    f"round{m}_{op}" for m in (44, 16)
    for op in ("decompose", "makehint", "makehint_eager", "usehint", "eager", "fast")
]
ROUND_OPS = set("""
    vmovdqa32 vmovdqu64 vpaddd vpandd vpblendmd vpbroadcastd vpcmpeqd
    vpcmpled vpcmpltd vpcmpneqd vpcmpnled vpcmpnltd vpmaxsd vpminsd
    vpminud vpmulld vpslld vpsrld vpsubd vpternlogd vptestnmd vpxor
    vzeroupper kortestw
""".split())
POLY_SCALAR = set("""
    add and cmp inc lea leave mov pop push ret shl shr sub xchg xor
""".split())
STACK = re.compile(r"\[[^\]]*\b(?:rsp|rbp|esp|ebp)\b")
VECTOR = re.compile(r"\b(?:[xyz]mm\d+|k[0-7])\b")
INDEX = re.compile(r"\[[^\]]*\*|\[[^\]]*\+(?:[re][a-z0-9]+|[xyz]mm\d+)\b")
LINE = re.compile(r"^\s*([a-f0-9]+):\s+(.+)$")


def ensure(condition, what):
    if not condition:
        raise ValueError(f"assembly audit failed for {what}")


def instructions(binary, name):
    text = subprocess.check_output(
        ["objdump", "-d", "-w", "-M", "intel", "--no-show-raw-insn",
         "--disassemble=" + name, str(binary)], text=True)
    ensure(f"<{name}>:" in text, name)
    rows = []
    for line in text.splitlines():
        match = LINE.match(line)
        if not match:
            continue
        raw = match[2].split("#")[0].strip()
        op, *rest = raw.split(None, 1)
        if op in {"notrack", "bnd"}:
            op, *rest = rest[0].split(None, 1)
        if re.search(r"\bnop\b", raw):
            op = "nop"
        ensure(op not in {"(bad)", ".byte"}, line)
        rows.append((op, rest[0] if rest else ""))
    ensure(rows, name)
    return rows


def memory(op, args):
    return op not in {"lea", "nop"} and ("[" in args or "PTR" in args)


def counts(name, rows):
    return dict(symbol=name, instructions=len(rows),
                vector_stack=sum(bool(STACK.search(a) and VECTOR.search(a))
                                 for op, a in rows if memory(op, a)),
                calls=sum(op == "call" for op, _ in rows),
                jcc=sum((op.startswith("j") and op != "jmp") or op.startswith("loop")
                        for op, _ in rows),
                jmp=sum(op == "jmp" for op, _ in rows),
                gather=sum("gather" in op for op, _ in rows),
                scatter=sum("scatter" in op for op, _ in rows),
                masked_memory=sum("{k" in a for op, a in rows if memory(op, a)),
                indexed_memory=sum(bool(INDEX.search(a)) for op, a in rows if memory(op, a)))


def check_round(name, rows):
    # No scalar instruction can write a pointer. All addresses must be
    # base+constant where base is an unmodified ABI argument register.
    ensure(rows[-1] == ("ret", ""), name)
    for op, args in rows[:-1]:
        reason = (name, op, args)
        if op in ROUND_OPS:
            if memory(op, args):
                ensure("{k" not in args and re.search(
                    r"ZMMWORD PTR \[(?:rdi|rsi|rdx)(?:\+0x[a-f0-9]+)?\]", args), reason)
        elif op == "mov":
            ensure(re.fullmatch(r"eax,0x[a-f0-9]+", args), reason)
        else:
            ensure((op, args) in {("xor", "eax,eax"), ("setne", "al")}, reason)


def check_poly(name, rows):
    # Coefficients stay in vector or mask registers and their work buffers.
    # Inspect transfers into scalar registers and the source of each jump.
    for i, (op, args) in enumerate(rows):
        reason = (name, op, args)
        if op.startswith(("v", "k")):
            ensure("gather" not in op and "scatter" not in op, reason)
            ensure(not (memory(op, args) and "{k" in args), reason)
            dest = args.split(",")[0]
            ensure(not dest or "PTR" in dest or re.match(r"^(?:[xyz]mm\d+|k[0-7])", dest),
                   reason)
        elif op == "jne":
            prev, src = rows[i - 1]
            guard = prev == "sub" and src.endswith("QWORD PTR fs:0x28")
            ensure((guard or (prev == "cmp" and "PTR" not in src))
                   and f"<{name}+" in args, reason)
        elif op == "call":
            ensure("<__stack_chk_fail@" in args, reason)
        elif op != "nop":
            ensure(op in POLY_SCALAR, reason)
            if memory(op, args):
                ensure(op in ("mov", "sub") and
                       ("fs:0x28" in args or re.search(
                           r"\[(?:rsp|rbp)(?:[+-]0x[a-f0-9]+)?\]", args)), reason)


def audit(binary):
    profiles = json.loads(Path(__file__).with_name("params.json").read_text())
    result = []
    for profile in profiles:
        for variant in TRIO:
            name = profile["name"] + "_" + variant
            rows = instructions(binary, name)
            info = counts(name, rows)
            if variant != "scalar":
                ensure(not info["calls"] and not info["vector_stack"], name)
                ensure(all(op not in {"push", "pop", "enter", "leave"} and
                           not re.search(r"\b(?:rsp|esp)\b", a) for op, a in rows), name)
                ensure(any("zmm" in a for _, a in rows), name)
            result.append(info)
    for name in ("pose_single", "pose_batch", "pose_layer"):
        result.append(counts(name, instructions(binary, name)))
    for shape in ("kem3", "kem4", "dsa65", "dsa87"):
        for variant in TRIO:
            name = f"poly_{shape}_{variant}"
            rows = instructions(binary, name)
            if variant != "scalar":
                check_poly(name, rows)
            result.append(counts(name, rows))
    scalar = [n + "_scalar" for n in ROUND_CT if not n.endswith(("_eager", "_fast"))]
    for name in ROUND_CT + scalar + ["round44_scalar", "round16_scalar"]:
        rows = instructions(binary, name)
        if name in ROUND_CT:
            check_round(name, rows)
        result.append(counts(name, rows))
    return result


if __name__ == "__main__":
    table = audit(sys.argv[1])
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
