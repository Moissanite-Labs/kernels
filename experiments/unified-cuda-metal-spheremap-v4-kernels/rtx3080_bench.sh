#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${ALLOW_DEVICE:-} != 1 || -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
    echo "Device opt-in and a visible device are required after the pause." >&2
    exit 2
fi
arch=${SM:-86}
[[ "$arch" == 86 || "$arch" == 90 ]] || exit 2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
out=$(mktemp -d "$PWD/../gpu-test.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
export TMPDIR="$out" CUDA_CACHE_PATH="$out/cache"
nvcc -std=c++17 -O3 --ftz=false --fmad=false -arch="sm_$arch" src/cuda/bench.cu -o "$out/benchmark"
"$out/benchmark"
