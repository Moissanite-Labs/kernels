#!/usr/bin/env bash
# Read-only replay of the recorded files.
set -euo pipefail
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$0")/.."
py="${PYTHON:-$HOME/.venvs/aletheia-gpu/bin/python3}"
test -x "$py" || py=python3
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
for mode in normal optimized warnings; do
    flags=(-I -B)
    if [[ $mode == optimized ]]; then flags=(-I -O -B); fi
    if [[ $mode == warnings ]]; then flags=(-I -B -W error); fi
    "$py" "${flags[@]}" bench/verify_exact_oracle.py >"$tmp/$mode.oracle"
    "$py" "${flags[@]}" bench/replay_analysis.py >"$tmp/$mode.json"
    cmp "$tmp/normal.oracle" "$tmp/$mode.oracle"
    cmp results/mode_checks.json "$tmp/$mode.json"
    echo "$mode passed"
done
cat "$tmp/normal.oracle"
sha256sum results/mode_checks.json
