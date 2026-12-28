#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=project.cu
case "$2" in equilibrium|language|single) src=dispatcher.cu ;; ssclv) src=chunk.cu ;; esac
nvcc -arch=sm_86 -std=c++17 -O3 --shared -Xcompiler=-Wall,-Wextra,-Werror,-Wconversion,-fPIC -Werror all-warnings "$src" -o "$1"
