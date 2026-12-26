#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export HF_HOME="/nonexistent"
export HF_HUB_CACHE="/nonexistent"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

python3 -I -B verify_v6_exact_and_overhead.py > "$tmp/e1"
python3 -I -O -B verify_v6_exact_and_overhead.py > "$tmp/e2"
python3 -I -B -W error verify_v6_exact_and_overhead.py > "$tmp/e3"
cmp -s "$tmp/e1" "$tmp/e2"
cmp -s "$tmp/e1" "$tmp/e3"
tail -n 1 "$tmp/e1"
sha256sum "$tmp/e1"

python3 -I -B bench_wd_csd_v6_gpu.py --dry-run > "$tmp/d1"
python3 -I -O -B bench_wd_csd_v6_gpu.py --dry-run > "$tmp/d2"
python3 -I -B -W error bench_wd_csd_v6_gpu.py --dry-run > "$tmp/d3"
cmp -s "$tmp/d1" "$tmp/d2"
cmp -s "$tmp/d1" "$tmp/d3"
sha256sum "$tmp/d1"

sha256sum -c SHA256SUMS
echo "ALL_CHECKS_PASS=1"
