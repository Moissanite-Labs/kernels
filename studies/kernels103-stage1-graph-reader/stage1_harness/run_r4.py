"""Three isolated, deterministic executions of each release check."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FLAGS = (["-I", "-B"], ["-I", "-O", "-B"], ["-I", "-B", "-W", "error"])


def main():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WEIGHTS="0", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", LC_ALL="C", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    report = {}
    for script in ("mutate_stage1_harness.py", "verify_stage1_harness.py"):
        runs = []
        for flags in FLAGS:
            p = subprocess.run([sys.executable, *flags, str(ROOT/script)], env=env,
                               capture_output=True, cwd=ROOT, timeout=360)
            out = p.stdout.decode("ascii")
            if p.returncode or p.stderr or not out.startswith("PASS ") or runs and out != runs[0]["stdout"]:
                raise RuntimeError((script, flags, p.returncode, out, p.stderr))
            runs.append(dict(flags=flags, exit=p.returncode, stdout=out, stderr_bytes=len(p.stderr),
                             sha256=hashlib.sha256(p.stdout).hexdigest()))
        report[script] = runs
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
