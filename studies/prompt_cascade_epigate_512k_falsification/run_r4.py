"""Run both stdlib entry points under all R4 modes in a read-only fresh copy."""

import os, sys, subprocess, tempfile, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest58 import *

SCRIPTS = ["verify_study.py", "mutate_study.py"]
MODES = ["-I -B", "-I -O -B", "-I -B -W error"]


def receipt_ok(rows):
    check(len(rows) == 6, "R4 inventory")
    for i, script in enumerate(SCRIPTS):
        group = rows[i * 3 : i * 3 + 3]
        check(
            [r["flags"] for r in group] == MODES and len(set(r["stdout"] for r in group)) == 1, "mode parity"
        )
        for r in group:
            check(
                r["script"] == script
                and r["exit"] == r["stderr_bytes"] == 0
                and r["stdout"]
                and sha(r["stdout"].encode()) == r["stdout_sha256"]
                and r["read_only"]
                and r["weights"] == 0,
                "capture",
            )
    return 3


def suite(core=False):
    files = verify_manifest() + ["SHA256SUMS"]
    with tempfile.TemporaryDirectory(prefix="study58-") as tmp:
        clone = Path(tmp) / "release"
        for f in files:
            p = clone / f
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, p)
            p.chmod(0o444)
        dirs = [clone] + [p for p in clone.rglob("*") if p.is_dir()]
        for p in dirs:
            p.chmod(0o555)
        try:

            def execute(spec):
                script, flags = spec
                with tempfile.TemporaryDirectory(dir=tmp) as home:
                    env = dict(
                        WEIGHTS="0",
                        CUDA_VISIBLE_DEVICES="",
                        PYTHONDONTWRITEBYTECODE="1",
                        HF_HUB_OFFLINE="1",
                        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                        HOME=home,
                        LC_ALL="C",
                        PATH="/usr/bin:/bin",
                    )
                    args = ["/usr/bin/python3", *flags.split(), str(clone / script)]
                    if core and script == SCRIPTS[0]:
                        args.append("--core")
                    result = subprocess.run(args, env=env, cwd=home, capture_output=True)
                    if result.returncode or result.stderr:
                        raise RuntimeError(
                            script
                            + " "
                            + flags
                            + " "
                            + str(result.returncode)
                            + " "
                            + result.stderr.decode()[-3000:]
                        )
                    return dict(
                        script=script,
                        flags=flags,
                        exit=result.returncode,
                        stderr_bytes=len(result.stderr),
                        read_only=True,
                        weights=0,
                        stdout=result.stdout.decode(),
                        stdout_sha256=sha(result.stdout),
                    )

            with ThreadPoolExecutor(max_workers=6) as pool:
                rows = list(pool.map(execute, [(s, f) for s in SCRIPTS for f in MODES]))
            receipt_ok(rows)
            check(all(digest(f) == digest(clone / f) for f in files), "clone changed")
            return rows
        finally:
            for p in dirs:
                p.chmod(0o755)


if __name__ == "__main__":
    rows = suite()
    check(rows == obj("R4_PARITY.json"), "R4 receipt drift")
    for r in rows:
        print(r["script"], r["flags"], "PASS", r["stdout_sha256"])
