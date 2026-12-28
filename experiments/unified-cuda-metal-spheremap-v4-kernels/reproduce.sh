#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
unset ALLOW_DEVICE DEVICE_INDEX
cd "$(dirname "$0")"
out=$(mktemp -d "$PWD/../verify.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
export TMPDIR="$out" XDG_CACHE_HOME="$out/cache" CUDA_CACHE_PATH="$out/device-cache"
python3 -I -B tests/tree.py
sha256sum -c SHA256SUMS
for f in *.sh validate-peer tests/*.sh; do bash -n "$f"; done
python3 -I -B tests/test_roofline.py
python3 -I -B src/python/roofline.py > "$out/roofline.csv"
cmp "$out/roofline.csv" results/roofline.csv
# The three suites have disjoint outputs. Collect every exit status before cleanup.
tests/formal.sh "$out" > "$out/check.log" 2>&1 &
proof=$!
tests/compile_cuda.sh "$out" > "$out/compile.log" 2>&1 &
compile=$!
status=0
tests/cpu.sh "$out" || status=1
wait "$proof" || status=1
wait "$compile" || status=1
cat "$out/check.log" "$out/compile.log"
((status==0)) || exit 1
python3 -I -B tests/reject_fixtures.py "$out/optimized-inputs"
python3 -I -B tests/tree.py
echo "CPU tests, compile-only checks and fresh proof replay passed."
