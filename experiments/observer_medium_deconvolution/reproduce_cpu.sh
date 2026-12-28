#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c SHA256SUMS
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -I -B src/verify_cpu.py > "$tmp/plain"
python3 -I -O -B src/verify_cpu.py > "$tmp/optimized"
python3 -I -B -W error src/verify_cpu.py > "$tmp/strict"
cmp "$tmp/plain" "$tmp/optimized"
cmp "$tmp/plain" "$tmp/strict"
cmp "$tmp/plain" results/summary.json
cat "$tmp/plain"
