#!/usr/bin/env bash
# Rebuild the searches, keeping distributed files read-only.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d "$PWD/.search.XXXXXXXX")
trap 'python3 -I -B -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
export TMPDIR="$tmp"
for src in signed xor polish orbit lift envelope; do
    g++ -std=c++17 -O3 -Wall -Wextra -Werror "src/$src.cpp" -o "$tmp/$src"
done
for job in signed xor polish; do
    "$tmp/$job" "$tmp" >"$tmp/$job.txt"
    cmp "$tmp/$job.txt" "results/$job.txt"
done
"$tmp/orbit" circuits/c3.slp "$tmp/c3.slp" >"$tmp/orbit.txt"
"$tmp/orbit" circuits/f444.slp "$tmp/atgl.slp" >"$tmp/atgl.txt"
for f in c3 f244 f333 f344 f444 fsym atgl sym30 sym32; do
    cmp "circuits/$f.slp" "$tmp/$f.slp"
done
"$tmp/lift" "$tmp" 512 >"$tmp/lift.txt"
"$tmp/envelope" "$tmp/envelope.bits" >"$tmp/envelope.txt"
for f in mod4.rows lift.txt envelope.txt orbit.txt atgl.txt; do
    cmp "results/$f" "$tmp/$f"
done
gzip -dc results/envelope.bits.gz | cmp - "$tmp/envelope.bits"
echo "C++17 search, lift, circuit and certificate replay passed"
