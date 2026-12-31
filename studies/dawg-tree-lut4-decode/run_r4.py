"""Run both CPU gates in three interpreter modes. Write only matching receipts."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = ""
base = Path(__file__).resolve().parent
python = Path.home() / ".venvs/aletheia-gpu/bin/python"
report = {}
for script, dest in [
    ("verify_dawg_prep.py", "verification.json"),
    ("mutate_dawg_prep.py", "mutations.json"),
]:
    records = []
    ref = None
    for flags in ("-I -B", "-I -O -B", "-I -B -W error"):
        child = subprocess.run(
            [str(python), *flags.split(), script],
            cwd=base,
            capture_output=True,
            timeout=300,
        )
        if child.returncode or child.stderr:
            raise RuntimeError(
                (script, flags, child.returncode, child.stderr.decode()[-2000:])
            )
        if ref is None:
            ref = child.stdout
        if ref != child.stdout:
            raise ValueError(f"{script} output changed under {flags}")
        json.loads(child.stdout)
        records.append(
            dict(
                flags=flags,
                rc=child.returncode,
                stderr_bytes=len(child.stderr),
                stdout_sha256=hashlib.sha256(child.stdout).hexdigest(),
            )
        )
        print(script, flags, records[-1]["stdout_sha256"], flush=True)
    (base / "receipts" / dest).write_bytes(ref)
    report[script] = records
(base / "R4_PARITY.json").write_text(
    json.dumps(dict(parity=True, runs=report), indent=2) + "\n"
)
