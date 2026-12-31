#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES=""
mkdir -p benchmarks
tmp=$(mktemp -d)
cleanup() {
    for output in plain optimized warnings; do
        if [[ -f "$tmp/$output" ]]; then unlink "$tmp/$output"; fi
    done
    rmdir "$tmp"
}
trap cleanup EXIT
python3 -I -B verify_exact.py >"$tmp/plain"
python3 -I -O -B verify_exact.py >"$tmp/optimized"
python3 -I -B -W error verify_exact.py >"$tmp/warnings"
cmp "$tmp/plain" "$tmp/optimized"
cmp "$tmp/plain" "$tmp/warnings"
cp "$tmp/plain" R4.txt
{
    printf 'mode,stdout_sha256,bytes\n'
    for name in plain optimized warnings; do
        case "$name" in
          plain) flags='-I -B' ;;
          optimized) flags='-I -O -B' ;;
          warnings) flags='-I -B -W error' ;;
        esac
        printf '%s,%s,%s\n' "$flags" "$(sha256sum "$tmp/$name" | cut -d' ' -f1)" "$(wc -c <"$tmp/$name")"
    done
} > benchmarks/parity.csv
cat benchmarks/parity.csv
