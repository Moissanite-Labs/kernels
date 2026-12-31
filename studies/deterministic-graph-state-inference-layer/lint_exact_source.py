#!/usr/bin/env python3
"""lint_exact_source.py <file.py> [<file2.py> ...]

Static exactness gate (independent, 0-shared-code).
Uses stdlib tokenize to strip COMMENT and STRING tokens first, so prose in
docstrings/comments never false-positives. Then rejects in real code:
  - float literals, float()/complex() calls
  - bare `assert` statements (must use explicit check functions)
  - imports outside an explicit stdlib allowlist
  - nondeterminism imports: random, uuid, time, datetime, secrets
  - builtin hash() calls (PYTHONHASHSEED-dependent for str/bytes)
Prints one line per finding; exit 1 if any finding, else prints OK line.
"""
import io
import re
import sys
import tokenize

ALLOWED_IMPORTS = {
    "sys", "os", "fractions", "math", "itertools", "functools", "collections",
    "heapq", "bisect", "array", "struct", "hashlib", "json", "re", "string",
    "typing", "dataclasses", "enum", "abc", "copy", "operator", "numbers",
    "tokenize", "io",
}
BANNED_MODULES = {"random", "uuid", "time", "datetime", "secrets"}

FLOAT_RE = re.compile(
    r"(?<![\w.])"
    r"(\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)"
    r"(?![\w.])"
)
BARE_ASSERT_RE = re.compile(r"^[ \t]*assert\b", re.M)
FLOAT_CALL_RE = re.compile(r"\b(float|complex)\s*\(")
IMPORT_RE = re.compile(r"^[ \t]*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.M)
HASH_CALL_RE = re.compile(r"\bhash\s*\(")


def code_only(src):
    """Return source with COMMENT and STRING token spans blanked to spaces
    (newlines preserved), so offsets/line numbers stay exact."""
    lines = src.splitlines(keepends=True)
    starts = []
    off = 0
    for ln in lines:
        starts.append(off)
        off += len(ln)
    chars = list(src)

    def blank(start, end):
        s = starts[start[0] - 1] + start[1]
        e = starts[end[0] - 1] + end[1]
        for i in range(s, min(e, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "

    try:
        toks = tokenize.generate_tokens(io.StringIO(src).readline)
        for tok in toks:
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                blank(tok.start, tok.end)
    except tokenize.TokenError:
        return src  # untokenizable: fall back to raw scan
    return "".join(chars)


def lint(path):
    findings = []
    if path.endswith("lint_exact_source.py"):
        return findings  # do not self-flag
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    src = code_only(raw)

    def line_of(pos):
        return src.count("\n", 0, pos) + 1

    for m in FLOAT_RE.finditer(src):
        findings.append(f"{path}:{line_of(m.start())}: float literal {m.group(0)!r}")
    for m in FLOAT_CALL_RE.finditer(src):
        findings.append(f"{path}:{line_of(m.start())}: float/complex() call")
    for m in BARE_ASSERT_RE.finditer(src):
        findings.append(f"{path}:{line_of(m.start())}: bare assert")
    for m in IMPORT_RE.finditer(src):
        mod = (m.group(1) or m.group(2) or "").split(".")[0]
        ln = line_of(m.start())
        if mod in BANNED_MODULES:
            findings.append(f"{path}:{ln}: banned nondeterminism import {mod}")
        elif mod not in ALLOWED_IMPORTS:
            findings.append(f"{path}:{ln}: non-allowlisted import {mod}")
    for m in HASH_CALL_RE.finditer(src):
        findings.append(f"{path}:{line_of(m.start())}: builtin hash() call")
    return findings


def main():
    paths = sys.argv[1:]
    if not paths:
        print("usage: lint_exact_source.py <file.py> [...]")
        return 2
    all_findings = []
    for p in paths:
        all_findings.extend(lint(p))
    for f in all_findings:
        print("FINDING " + f)
    if all_findings:
        print(f"LINT_FAIL files={len(paths)} findings={len(all_findings)}")
        return 1
    print(f"LINT_OK files={len(paths)} findings=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
