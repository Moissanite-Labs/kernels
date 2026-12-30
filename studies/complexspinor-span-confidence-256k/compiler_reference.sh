#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/.cache/tmp"
mkdir -p build "$TMPDIR"
nvcc -std=c++17 -O3 -arch=sm_86 -Xptxas=-v -Xcompiler=-fPIC --shared --cudart static \
    ../prior_priority_eviction_128k/nl5_priority.cu -o .cache/baseline.so > build/baseline.log 2>&1
