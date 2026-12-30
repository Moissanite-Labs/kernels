#!/usr/bin/env bash
set -euo pipefail
mkdir -p build
nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fPIC --shared --cudart static ledger48.cu -o build/ledger48.so
