#!/usr/bin/env bash
set -euo pipefail
: "${ALETHEIA_RESOURCE_GUARD_ACTIVE:?run with the resource guard}"
test "$ALETHEIA_RESOURCE_GUARD_ACTIVE" = 1
base="$HOME/.cache/aletheia-snaps/gpu_wdcsd_v51"
mkdir -p "$base"
export TMPDIR="$base" CUDA_CACHE_PATH="$base/cache" OMP_NUM_THREADS=4
source_dir=$(cd "$(dirname "$0")/../cuda" && pwd)
cd "$base"
nvcc -O3 -arch=sm_86 -std=c++17 --shared -Xcompiler=-fPIC -Xptxas=-v \
  "$source_dir/wd_csd_v51_banked_gather.cu" -o gather.so 2>ptxas.log || { cat ptxas.log; exit 1; }
if grep -E 'warning|[1-9][0-9]* bytes spill' ptxas.log; then exit 1; fi
sha256sum "$source_dir/wd_csd_v51_banked_gather.cu" | cut -c1-64 >built.sha
