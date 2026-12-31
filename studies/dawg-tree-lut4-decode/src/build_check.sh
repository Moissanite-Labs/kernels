#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
nvcc --version
flags=(-std=c++17 -O3 --gpu-architecture=sm_86 -Xcompiler=-Wall,-Wextra,-Werror,-Wconversion,-fPIC
       -Wconversion -Werror all-warnings -Xptxas=-v,-warn-spills,-Werror)
nvcc "${flags[@]}" -c tree_lut4_gemm.cu -o "$tmp/tree.o" 2>&1 | tee "$tmp/log"
if grep -Eiq 'warning|[1-9][0-9]* bytes spill' "$tmp/log"; then exit 1; fi
test "$(grep -c 'Compiling entry function' "$tmp/log")" -eq 13
if [[ $# -eq 1 ]]; then
    nvcc -arch=sm_86 --shared "$tmp/tree.o" -o "$1"
    nm -D --defined-only "$1" | grep -E ' T tree_(rotate|multi)$'
fi
echo 'compile sm_86 RC=0'
