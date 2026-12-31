#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
nvcc -arch=sm_86 -std=c++17 -O3 --shared -Xcompiler=-Wall,-Wextra,-Werror,-fPIC -Werror all-warnings project.cu fit.cu -o "$1"
