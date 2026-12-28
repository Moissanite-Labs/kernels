"""Verify the complete file set, including hidden files, before building."""
import hashlib
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
found = set()
for path in root.rglob("*"):
    name = path.relative_to(root).as_posix()
    if path.is_symlink() or not (path.is_dir() or path.is_file()):
        raise ValueError(f"unexpected file type {name}")
    if path.is_file() and name != "SHA256SUMS":
        found.add(name)
entries = set()
for row in (root / "SHA256SUMS").read_text().splitlines():
    match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_./-]+)", row)
    if match is None:
        raise ValueError("invalid manifest entry")
    digest, name = match.groups()
    if name in entries or name not in found:
        raise ValueError(f"duplicate or missing file {name}")
    entries.add(name)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"digest mismatch for {name}")
if entries != found:
    raise ValueError(f"unlisted files {found - entries}")
print("verified manifest entries", len(entries))
