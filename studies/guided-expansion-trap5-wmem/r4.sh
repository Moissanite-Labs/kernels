#!/usr/bin/env bash
# Rebuild deterministic verification receipts without touching the GPU.
set -euo pipefail
cd -- "$(dirname -- "$0")"
venv="python3"
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT

compare_modes() {
    local script=$1
    shift
    sha256sum "$script"
    "$venv" -I -B "$script" "$@" >"$temp/normal" 2>"$temp/err1" || { cat "$temp/err1" >&2; exit 1; }
    "$venv" -I -O -B "$script" "$@" >"$temp/opt" 2>"$temp/err2" || { cat "$temp/err2" >&2; exit 1; }
    "$venv" -I -B -W error "$script" "$@" >"$temp/warn" 2>"$temp/err3" || { cat "$temp/err3" >&2; exit 1; }
    cmp "$temp/normal" "$temp/opt"
    cmp "$temp/normal" "$temp/warn"
    cmp "$temp/err1" "$temp/err2"
    cmp "$temp/err1" "$temp/err3"
    test ! -s "$temp/err1"
    cat "$temp/normal"
    echo "stdout SHA-256 $(sha256sum < "$temp/normal" | cut -d' ' -f1)"
    echo '-I -B | -I -O -B | -I -B -W error   identical stdout and empty stderr'
}

{
    echo 'Raw verification'
    compare_modes verify_exact_math.py
    compare_modes verify_study_exact.py --raw-only
    echo 'R4 PASS'
} > "$temp/proof"
cp "$temp/proof" results/validation_r4.txt
"$venv" -I -B build_results.py
{
    echo 'Final verification'
    compare_modes verify_exact_math.py
    compare_modes verify_study_exact.py
    echo 'R4 PASS'
} > "$temp/final"
cp "$temp/final" R4.txt
cat R4.txt
