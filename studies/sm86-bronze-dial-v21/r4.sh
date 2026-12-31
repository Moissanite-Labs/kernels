#!/usr/bin/env bash
# CPU-only replay, about half a minute. Each Python mode runs in its own scratch copy; every regenerated file must equal the shipped one.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES=""
SRC=$PWD; D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
if grep -nE '^\s*assert\b' ./*.py; then echo 'bare assert'; exit 1; fi
OUT="frozen_s2.json results_v21.json predictions_v21.csv programs_from_tapes.csv identifiability.json"
g++ -std=c++20 -O2 -Wall -Wextra -Werror fit_s2.cpp -o "$D/fit" -pthread
mode() {  # name, flags
    mkdir -p "$D/$1/v"; cp common.py law_s2.py law_s2.hpp fit_s2.cpp fit_train.py validate.py identifiability.py ./*.gz predictions_v2.csv PREREGISTRATION_V21.md "$D/$1/v/"
    for s in fit_train validate identifiability; do nice python3 $2 "$D/$1/v/$s.py" "$D/fit" > "$D/$1/$s.txt"; done
    for f in $OUT; do cmp "$SRC/$f" "$D/$1/v/$f"; done
}
(g++ -std=c++20 -O2 -Wall -Wextra -Werror test_branchless_ptx_synth.cpp -o "$D/t") & c=$!
(nvcc -std=c++20 --Werror all-warnings -arch=sm_86 -cubin -o "$D/k.cubin" sm86_compile_check.cu && cuobjdump -sass "$D/k.cubin" > "$D/k.sass") & n=$!
mode isolated '-I -B' & a=$!; mode optimized '-I -O -B' & o=$!; mode werror '-I -B -W error' & w=$!
wait $c; wait $n; wait $a; wait $o; wait $w
"$D/t" programs_from_tapes.csv > "$D/cpp.txt"
i=0; for f in '-I -B' '-I -O -B' '-I -B -W error'; do i=$((i + 1)); python3 $f check_sm86.py "$D/k.sass" > "$D/sm86_$i.txt"; cmp "$D/sm86_1.txt" "$D/sm86_$i.txt"; done
for s in fit_train validate identifiability; do cmp "$D/isolated/$s.txt" "$D/optimized/$s.txt"; cmp "$D/isolated/$s.txt" "$D/werror/$s.txt"; done
cat "$D"/isolated/{fit_train,validate,identifiability}.txt "$D/cpp.txt" "$D/sm86_1.txt" > r4_stdout.txt
echo "R4 3/3 modes identical, regenerated files match, stdout sha256 $(sha256sum < r4_stdout.txt | cut -d' ' -f1)"
