#!/usr/bin/env bash
# CPU-only replay in three Python modes at the same time, about 15 seconds. All three outputs must match r4_stdout.txt byte for byte.
# ./r4.sh --write stores a new r4_stdout.txt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES=""
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
if grep -nE '^\s*assert\b' ./*.py; then echo 'bare assert'; exit 1; fi
nice python3 -I -B eim1_bare_chip_sim.py > "$D/1" & a=$!
nice python3 -I -O -B eim1_bare_chip_sim.py > "$D/2" & b=$!
nice python3 -I -B -W error eim1_bare_chip_sim.py > "$D/3" & c=$!
wait $a; wait $b; wait $c
cmp "$D/1" "$D/2"; cmp "$D/1" "$D/3"
[ "${1:-}" = --write ] && cp "$D/1" r4_stdout.txt
cmp "$D/1" r4_stdout.txt
echo "R4 3/3 modes identical, stdout sha256 $(sha256sum < r4_stdout.txt | cut -d' ' -f1)"
