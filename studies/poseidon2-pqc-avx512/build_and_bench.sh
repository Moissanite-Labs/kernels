#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES=""
make clean
make all
./run_r4.sh
python3 -I -B audit.py libposeidon2_pqc.so >benchmarks/assembly.csv
python3 -I -B loop_counts.py >benchmarks/loops.csv
python3 -I -B time_native.py
python3 -I -B results.py
./manifest.sh
