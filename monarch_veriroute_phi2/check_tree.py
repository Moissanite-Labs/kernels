# SPDX-License-Identifier: Apache-2.0
"""Check only this module and its dedicated workflow."""
import ast
from pathlib import Path
import re
import subprocess

workflow = "../.github/workflows/verify-monarch-veriroute-phi2.yml"
paths = subprocess.check_output(["git", "ls-files", "-z", "--", ".", workflow])
paths = [Path(p.decode()) for p in paths.split(b"\0") if p]
if Path(workflow) not in paths or Path("results.json") not in paths:
    raise SystemExit("Missing workflow or live results")
forbidden = re.compile(
    r"/(?:ho" r"me|Users)/|(?:hf|ghp|gho)_[A-Za-z0-9]{20}|github_pat_[\w]{20}"
    r"|sk-(?:proj-)?[A-Za-z0-9_-]{20}|AKIA[0-9A-Z]{16}"
    r"|\b(?:LP" r"I-|SO" r"P-|C" r"S-|B" r"29\b|P" r"5\w*|Tra" r"ck S)"
)
for path in paths:
    if path.is_symlink() or path.stat().st_size > 200000:
        raise SystemExit(f"Unexpected artifact {path}")
    if path.suffix not in {".h", ".c", ".py", ".md"} and path.as_posix() not in {
            "Makefile", "results.json", workflow}:
        raise SystemExit(f"Unexpected file {path}")
    s = path.read_text(encoding="utf-8")
    if "\0" in s or forbidden.search(s):
        raise SystemExit(f"Check contents of {path}")
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(s, filename=str(path))):
            if isinstance(node, ast.Assert):
                raise SystemExit(f"Optimizable assertion in {path}")
            if path.name == "verify_exact_q.py" and (
                isinstance(node, ast.Div) or
                (isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)))
            ):
                raise SystemExit("Inexact arithmetic in rational oracle")
print(f"Checked {len(paths)} tracked sources and receipts")
