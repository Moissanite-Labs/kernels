#!/usr/bin/env python3
"""Replay the recorded RTX 3080 calibration on a CPU."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_checks import need
from step0 import score_step0_calibrator
from step0b import score_step0b
from step0b.isolation import diagnose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", type=Path, help="cross-check issue times with the compiled C++ verifier")
    args = parser.parse_args()

    step0 = score_step0_calibrator.replay()
    step0b = score_step0b.replay()
    diagnose.replay()
    if args.cpp:
        schedule = "\n".join(step0 + step0b) + "\n"
        result = subprocess.run([args.cpp.resolve()], input=schedule, text=True,
                                stdout=subprocess.PIPE, check=True)
        need(result.stdout == f"{len(step0) + len(step0b)}\n", "C++ verifier count")
        print(f"C++ verifier accepted {len(step0) + len(step0b)} schedules")
    print("CPU_REPLAY=PASS")


if __name__ == "__main__":
    main()
