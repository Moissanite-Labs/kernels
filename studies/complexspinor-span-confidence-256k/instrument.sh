#!/usr/bin/env bash
set -euo pipefail
export TMPDIR="$PWD/.cache/tmp"
python3 -I -B instrument.py
nvcc -std=c++17 -O3 -arch=sm_86 -Xptxas=-v -Xcompiler=-fPIC --shared --cudart static build/instrument.cu -o build/instrument.so >build/instrument.log 2>&1
