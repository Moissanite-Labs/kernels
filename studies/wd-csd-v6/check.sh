#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export HF_HOME="/nonexistent"
export HF_HUB_CACHE="/nonexistent"

if ! command -v sha256sum >/dev/null; then
    sha256sum() { shasum -a 256 "$@"; }
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

python3 -I -B verify_v6_exact_and_overhead.py > "$tmp/e1"
python3 -I -O -B verify_v6_exact_and_overhead.py > "$tmp/e2"
python3 -I -B -W error verify_v6_exact_and_overhead.py > "$tmp/e3"
cmp -s "$tmp/e1" "$tmp/e2"
cmp -s "$tmp/e1" "$tmp/e3"
tail -n 1 "$tmp/e1"
sha256sum < "$tmp/e1"

python3 -I -B bench_wd_csd_v6_gpu.py --dry-run > "$tmp/d1"
python3 -I -O -B bench_wd_csd_v6_gpu.py --dry-run > "$tmp/d2"
python3 -I -B -W error bench_wd_csd_v6_gpu.py --dry-run > "$tmp/d3"
cmp -s "$tmp/d1" "$tmp/d2"
cmp -s "$tmp/d1" "$tmp/d3"
sha256sum < "$tmp/d1"

export TRITON_INTERPRET=1
python3 -I -B test_v6_cpu.py > "$tmp/t1"
python3 -I -O -B test_v6_cpu.py > "$tmp/t2"
python3 -I -B -W error test_v6_cpu.py > "$tmp/t3"
cmp "$tmp/t1" "$tmp/t2"
cmp "$tmp/t1" "$tmp/t3"
cat "$tmp/t1"
sha256sum < "$tmp/t1"

sha256sum -c SHA256SUMS
echo "ALL_CHECKS_PASS=1"
