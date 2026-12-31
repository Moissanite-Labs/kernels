#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/.cache/tmp"
mkdir -p build "$TMPDIR"
nvcc -std=c++17 -O3 -arch=sm_86 -Xptxas=-v -Xcompiler=-fPIC --shared --cudart static nl5_spanconf.cu -o build/nl5.so
