#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
nvcc -std=c++17 -O3 -arch=sm_86 -Xptxas=-v -Xcompiler=-fPIC --shared --cudart static nl5.cu -o build/nl5.so
