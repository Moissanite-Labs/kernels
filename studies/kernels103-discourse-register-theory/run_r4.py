"""Write the deterministic receipt to stdout. Self-contained, CPU only."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLAGS = (("-I", "-B"), ("-I", "-O", "-B"), ("-I", "-B", "-W", "error"))
SCRIPTS = ("discourse_register_sim.py", "verify_theory.py", "mutate_theory.py")
EXAMPLE = b"Maya is Ali's mentor.She later became Sam's advisor.Who is the advisor of Sam?"


def main():
    if sys.argv[1:] not in ([], ["--standalone"]):
        raise SystemExit("usage: run_r4.py [--standalone]")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", LC_ALL="C")
    report = {
        "sha256": {
            s: hashlib.sha256(ROOT.joinpath(s).read_bytes()).hexdigest() for s in (*SCRIPTS, "run_r4.py")
        },
        "runs": {},
    }
    for i, script in enumerate(SCRIPTS):
        args = sys.argv[1:] if i == 1 else []
        reference = None
        runs = []
        for flags in FLAGS:
            p = subprocess.run(
                [sys.executable, *flags, script, *args],
                cwd=ROOT,
                env=env,
                input=EXAMPLE if i == 0 else b"",
                capture_output=True,
                check=False,
                timeout=360,
            )
            if p.returncode or p.stderr or (reference is not None and reference != p.stdout):
                raise RuntimeError((script, flags, p.returncode, p.stdout, p.stderr))
            if i == 0:
                if json.loads(p.stdout.splitlines()[-1])["answer"] != "Maya":
                    raise ValueError("cli answer")
            elif not p.stdout.startswith(b"PASS "):
                raise ValueError("unverified")
            reference = p.stdout
            runs.append(
                {
                    "flags": flags,
                    "exit": p.returncode,
                    "stderr_bytes": len(p.stderr),
                    "stdout_bytes": len(reference),
                    "stdout_sha256": hashlib.sha256(reference).hexdigest(),
                }
            )
        report["runs"][script] = {"args": args, "runs": runs, "stdout": reference.decode("ascii")}
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
