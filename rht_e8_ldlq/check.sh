#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-python3}"
"$py" -I -B verify.py normal > build/normal.txt
"$py" -I -O -B verify.py optimized > build/optimized.txt
"$py" -I -B -W error verify.py warnings > build/warnings.txt
cmp build/normal.txt build/optimized.txt
cmp build/normal.txt build/warnings.txt
cp build/normal.txt results/check.log
sha256sum build/{normal,optimized,warnings}.txt | tee results/checks.txt
paste <(printf '%s\n' normal optimized warnings) <(cat build/{normal,optimized,warnings}.rss) > results/check_rss_kib.txt
