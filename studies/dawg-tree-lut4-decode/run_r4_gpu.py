"""CPU-only R4. Rebuild evidence manifest before and after publishing receipts."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_gpu_bench as v

PY = Path.home() / ".venvs/aletheia-gpu/bin/python"
FLAGS = ("-I -B", "-I -O -B", "-I -B -W error")
OUT = v.ROOT / "receipts_gpu"
REPORT = v.ROOT / "R4_PARITY_GPU.json"
SCRIPTS = {
    "verify_gpu_bench.py": "verification.json",
    "mutate_gpu_bench.py": "mutations.json",
    "verify_dawg_prep.py": "prep_verification.json",
    "mutate_dawg_prep.py": "prep_mutations.json",
}


def seal():
    manifest = v.ROOT / "SHA256SUMS_GPU.txt"
    names = v.inventory()
    data = "".join(f"{v.digest(v.ROOT / n)}  {n}\n" for n in sorted(names))
    manifest.write_text(data)
    v.verify_manifest(manifest.read_text(), names)


def run(files):
    outputs, checks = {}, {}
    for name in files:
        checks[name] = []
        for flags in FLAGS:
            p = subprocess.run(
                [str(PY), *flags.split(), name],
                cwd=v.ROOT,
                capture_output=True,
                timeout=300,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            if p.returncode or p.stderr:
                raise RuntimeError(
                    (name, flags, p.returncode, p.stderr.decode()[-2500:])
                )
            path = SCRIPTS[name]
            v.check(
                p.stdout == outputs.setdefault(path, p.stdout),
                "interpreter output changed",
            )
            receipt = json.loads(p.stdout)
            if "mutate" in name:
                v.check(
                    receipt["survivors"] == 0 and receipt["killed"] > 0,
                    "mutation suite",
                )
            h = hashlib.sha256(p.stdout).hexdigest()
            checks[name].append(
                dict(
                    flags=flags,
                    rc=p.returncode,
                    stderr_bytes=len(p.stderr),
                    stdout_sha256=h,
                )
            )
            print(name, flags, h, flush=True)
    return outputs, checks


def main():
    v.check(
        not sys.argv[1:] or sys.argv[1:] == ["--check"],
        "usage: run_r4_gpu.py [--check]",
    )
    count = v.no_asserts()
    verify = bool(sys.argv[1:])
    if not verify:
        seal()
    outputs, checks = run(SCRIPTS)
    record = dict(parity=True, python_files=count, bare_asserts=0, runs=checks)
    if verify:
        v.check(record == v.read(REPORT), "R4 mismatch")
        for name, content in outputs.items():
            v.check((OUT / name).read_bytes() == content, "receipt mismatch")
    else:
        for name, content in outputs.items():
            (OUT / name).write_bytes(content)
        REPORT.write_text(json.dumps(record, indent=2) + "\n")
        seal()
    v.verify_manifest((v.ROOT / "SHA256SUMS_GPU.txt").read_text(), v.inventory())


if __name__ == "__main__":
    main()
