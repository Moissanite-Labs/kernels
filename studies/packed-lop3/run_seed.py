"""Run one seed and check device memory after the CUDA process exits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=("42", "43", "44", "vector", "tiled", "width40"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    output = args.out_dir
    if args.seed == "width40":
        output = output / "width40"
    command = [sys.executable, "-I", "-B", str(Path(__file__).with_name("benchmark.py")),
               "--run-gpu", "--dataset", "both", "--epochs", "120", "--trials", "30",
               "--seed", str(args.seed), "--out-dir", str(output)]
    if args.offline:
        command.append("--offline")
    if args.seed in ("vector", "tiled"):
        command = [sys.executable, "-I", "-B", str(Path(__file__).with_name("compare_pack.py")), str(output), args.seed]
    elif args.seed == "width40":
        command[command.index("--seed") + 1] = "42"
        command[command.index("--dataset") + 1] = "fashion_mnist"
        command.extend(["--load-control", "--width", "40"])
    elif args.seed != "42":
        command.append("--training-only")
    subprocess.run(command, check=True)
    samples = []
    for _ in range(10):
        mib = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                         "--format=csv,noheader,nounits"], text=True).strip())
        samples.append(mib)
        if mib < 50:
            break
        time.sleep(0.5)
    with (output / f"post_{args.seed}.json").open("w") as f:
        json.dump({"post_exit_mib": samples}, f)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    print("post_exit_mib", samples)


if __name__ == "__main__":
    main()
