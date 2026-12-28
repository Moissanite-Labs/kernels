#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LEAN_NUM_THREADS=2
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d "$PWD/.verify.XXXXXXXX")
trap 'python3 -I -B -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$work"' EXIT
export TMPDIR="$work" XDG_CACHE_HOME="$work/cache"
if test -f SHA256SUMS; then sha256sum --quiet -c SHA256SUMS; fi
python3 -I -B src/emit.py "$work"
python3 -I -B src/obstruction.py "$work"
cmp "$work/Circuits.lean" Circuits.lean
cmp "$work/Parity.lean" Parity.lean
cmp "$work/exact.hpp" include/exact.hpp
for src in check dial; do
    g++ -std=c++17 -O3 -Iinclude -Wall -Wextra -Werror "src/$src.cpp" -o "$work/$src"
done
"$work/check" >"$work/cpp.txt"
cmp "$work/cpp.txt" results/cpp.txt
"$work/dial" "$work"
for f in banks sonogram tight; do cmp "$work/$f.csv" "results/$f.csv"; done
for mode in isolated optimized warnings; do
    args=(-I -B)
    case "$mode" in
        optimized) args=(-I -O -B);;
        warnings) args=(-I -B -W error);;
    esac
    python3 "${args[@]}" src/oracle.py >"$work/oracle.txt"
    python3 "${args[@]}" src/probe.py "$work/dial" "$work" >"$work/probe.txt"
    for name in oracle probe; do cmp "$work/$name.txt" "results/$name.txt"; done
    echo "$mode passed"
done
if test -n "${WEFT_QUANT:-}"; then
    g++ -std=c++17 -O3 -Iinclude -Wall -Wextra -Werror src/weft.cpp -o "$work/weft"
    "${NUMPY_PYTHON:-python3}" -I -B -W error src/weft.py "$WEFT_QUANT" "$work/weft"
fi
if test "${1:-}" = --cpu-only; then exit 0; fi
lake build --wfail
for mod in Circuits Dial Parity; do
    lake env "$HOME/.local/bin/leanchecker" --fresh -v "$mod"
    echo "checked $mod"
done
