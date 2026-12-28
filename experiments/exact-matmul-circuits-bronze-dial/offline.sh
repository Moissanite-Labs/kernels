#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d "$PWD/.offline.XXXXXXXX")
trap 'python3 -I -B -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$work"' EXIT
export TMPDIR="$work"
for sm in 80 86 90; do
    nvcc -std=c++17 --cubin -arch=sm_$sm -Xptxas=-v -Iinclude src/offline.cu -o "$work/$sm.cubin" 2>"$work/$sm.log" || { cat "$work/$sm.log" >&2; exit 1; }
    echo "sm_$sm"
    grep -E 'entry function|bytes stack frame|Used [0-9]+ registers' "$work/$sm.log"
    test "$(grep -c '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' "$work/$sm.log")" -eq 6
done
