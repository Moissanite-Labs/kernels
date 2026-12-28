#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=project.cu
nvcc -arch=sm_86 -std=c++17 -O3 --shared -Xcompiler=-Wall,-Wextra,-Werror,-Wconversion,-fPIC -Werror all-warnings "$src" -o "$1"
