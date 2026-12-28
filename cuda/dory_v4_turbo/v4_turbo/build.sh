#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
arch=${CUDA_ARCH:-}
visible=${CUDA_VISIBLE_DEVICES:-0}
if [[ -z "$arch" ]]; then
    arch=$("${PYTHON:-python3}" -I -B -c 'import torch; print("%d%d" % torch.cuda.get_device_capability())' 2>/dev/null) || arch=""
fi
if [[ -z "$arch" ]]; then
    arch=$(nvidia-smi --id="${visible%%,*}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sed -n '1s/\.//p') || arch=""
fi
arch=${arch:-86}
arch=${arch#sm_}
[[ "$arch" =~ ^[0-9]{2,3}$ && "$arch" -ge 80 ]] || { echo "Expected CUDA_ARCH=80 or newer" >&2; exit 2; }
out=${1:-"$src/kernels.so"}
echo "Building CUDA kernels for sm_$arch" >&2
nvcc -O3 -DPAIR_TABLE -arch="sm_$arch" -Xcompiler -Wall,-Wextra,-Werror,-Wconversion,-fPIC \
    -Wconversion -Werror all-warnings -std=c++17 --shared \
    "$src"/{project,chunk_gemv_bf16,chunk_lut4_gemv,v4_turbo_lut4,dispatcher}.cu -o "$out"
