#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASAN_OPTIONS=halt_on_error=1:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "${tmp:?}"' EXIT
trap 'exit 1' HUP INT TERM

kernels="routing elastic sampling"
for mode in "-I -B" "-I -O -B" "-I -B -W error"; do
    for name in $kernels verify; do
        python3 $mode "$name.py"
    done > "$tmp/oracle"
    cmp replay.txt "$tmp/oracle"
done

for build in opt san; do
    if [ "$build" = opt ]; then
        set -- -O3
    else
        set -- -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
            -fno-omit-frame-pointer -no-pie
    fi
    for name in $kernels; do
        gcc -std=c11 -pedantic -Wall -Wextra -Werror "$@" "$name.c" -o "$tmp/$name"
        "$tmp/$name"
    done > "$tmp/proof"
    for name in elastic sampling; do
        "$tmp/$name" --bench > "$tmp/rate"
        printf '%s ' "$build" >&2
        cat "$tmp/rate" >&2
        cut -d ' ' -f 1-3 "$tmp/rate" >> "$tmp/proof"
    done
    cmp "$tmp/oracle" "$tmp/proof"
done
cat "$tmp/proof"
