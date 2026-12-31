#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
sha256sum --quiet -c SHA256SUMS
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
for mode in isolated optimized strict; do
    flags=(-I -B)
    case "$mode" in
        optimized) flags=(-I -O -B) ;;
        strict) flags=(-I -B -W error) ;;
    esac
    python3 "${flags[@]}" src/replay.py "$tmp/$mode" > "$tmp/$mode.txt"
    cmp "$tmp/$mode.txt" results/summary.json
    cmp "$tmp/$mode/summary.json" results/summary.json
    cmp "$tmp/$mode/paired.svg" results/paired.svg
    cmp "$tmp/$mode/RESULTS.md" RESULTS.md
done
cat results/summary.json
