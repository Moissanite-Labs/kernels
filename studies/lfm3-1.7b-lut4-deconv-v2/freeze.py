"""Register the selected state before accessing the evaluation corpus."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preflight import sha

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
STAGES = ("start", "scalar", "adaptive", "second", "selection")
FILES = (
    "PROTOCOL.md",
    "pins.json",
    "results/registration.sha256",
    "results/overlap.json",
    "results/drift.json",
    *("results/" + s + ".json" for s in STAGES),
    "preflight.py",
    "common.py",
    "start.py",
    "sequential.py",
    "ridge.py",
    "lut4.py",
    "choose.py",
    "freeze.py",
    "evaluate.py",
    "score.py",
    "runtime.py",
    "cold.py",
    "decode.py",
    "telemetry.py",
    "checks.py",
    "m2_grid.json",
    "audit.py",
    "parity.py",
    "candidate.py",
)
LOCK = RES / "freeze.sha256"


def manifest():
    for line in (RES / "registration.sha256").read_text().splitlines():
        expected, name = line.split()
        if sha(HERE / name) != expected:
            raise ValueError(name)
    return "".join(f"{sha(HERE / name)}  {name}\n" for name in FILES)


def verify():
    if LOCK.read_text() != manifest():
        raise ValueError("freeze mismatch")
    return sha(LOCK)


if __name__ == "__main__":
    contents = manifest()
    with LOCK.open("x") as f:
        f.write(contents)
    print("frozen", verify())
