#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

python3 -I -B verify_replay.py > "$scratch/normal"
python3 -I -O -B verify_replay.py > "$scratch/optimized"
python3 -I -B -W error verify_replay.py > "$scratch/warnings"
cmp "$scratch/normal" "$scratch/optimized"
cmp "$scratch/normal" "$scratch/warnings"
cat "$scratch/normal"
for mode in normal optimized warnings; do
    digest=$(sha256sum < "$scratch/$mode")
    printf '%s %s\n' "$mode" "${digest%% *}"
done
