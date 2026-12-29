#!/usr/bin/env bash
set -euo pipefail
out=${1:?supply a scratch directory}
export TMPDIR="$out" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
g++ --version | head -n1
for mode in optimized sanitized; do
    if [[ "$mode" == optimized ]]; then
        flags=(-O3)
    else
        flags=(-O1 -g -no-pie -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    fi
    flags+=(-std=c++17 -Wall -Wextra -Werror -ffp-contract=off)
    echo "$mode g++ ${flags[*]}"
    for name in projection attention lanes banks fixtures metal_cpu; do
        exe="$out/$mode-$name"
        g++ "${flags[@]}" "tests/$name.cpp" -o "$exe"
        case "$name" in
            banks)
                "$exe" | tee "$out/$mode-banks.csv"
                cmp results/banks.csv "$out/$mode-banks.csv" ;;
            fixtures)
                "$exe" "$out/$mode-inputs"
                python3 -I -B src/metal/bench_mlx.py "$out/$mode-inputs" --validate ;;
            metal_cpu) "$exe" "$out/$mode-inputs" ;;
            *) "$exe" ;;
        esac
    done
    echo "$mode exit=0"
done
diff -r "$out/optimized-inputs" "$out/sanitized-inputs"
