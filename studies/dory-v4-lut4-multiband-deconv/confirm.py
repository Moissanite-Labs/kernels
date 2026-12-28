"""Check all public payloads and receipts against the measured run."""

import json, os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from card import check_card, NAME, render, measured
from data import check
from runtime_files import runtime_files

out = Path(sys.argv[1])
dest = Path(os.environ.get("DORY_STAGE_DIR", "staged")) / NAME
audit = json.loads((out / "audit.json").read_text())
fit = measured(out)
record = audit["disk_reload"]
check(Path(record["path"]) == dest and not dest.is_symlink(), "destination")
check(
    (dest / "README.md").read_text() == render(fit, audit, record["sha256"]),
    "model card",
)
print(check_card(dest / "README.md"))
check(not any(p.is_symlink() for p in dest.rglob("*")), "symlinks")
names = sorted(
    p.relative_to(dest).as_posix()
    for p in dest.rglob("*")
    if p.is_file() and p.name != "SHA256SUMS"
)
entries = [
    line.split("  ", 1) for line in (dest / "SHA256SUMS").read_text().splitlines()
]
check([k for _, k in entries] == names, "coverage or order")
subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=dest, check=True)
manifest = {k: h for h, k in entries}
receipt = json.loads((dest / "verification_receipt.json").read_text())
manifest.pop("verification_receipt.json")
check(
    receipt["file_sha256"] == manifest
    and manifest["model.safetensors"] == record["sha256"],
    "checksum receipt",
)
check(receipt["reload"] == {k: v for k, v in record.items() if k != "path"}, "reload")
base = json.loads((out / "pre.json").read_text())
changes = runtime_files(
    dest.with_name(NAME.removesuffix("-Deconv")), base, record["sha256"]
)
for name, h in manifest.items():
    if name in changes:
        check((dest / name).read_bytes() == changes[name], "runtime " + name)
    elif name not in ("model.safetensors", "README.md", "NVML_TELEMETRY.json"):
        check(base["packed/" + name] == h, "source " + name)
check(
    receipt["cold_logit_sha256"] == fit["logit_sha256"]
    and receipt["timing"] == audit["cold"]["timing"]
    and receipt["criteria"] == fit["criteria"]
    and receipt["greedy"] == fit["greedy"],
    "cold receipt",
)
for mode in ("-I -B", "-I -O -B", "-I -B -W error"):
    subprocess.run([sys.executable, *mode.split(), "test_cpu.py"], cwd=dest, check=True)
