#!/usr/bin/env bash
# The operator assigns a single device. Never change CUDA visibility here.
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_VISIBLE_DEVICES:?Expose the assigned RTX 3080 only in the authorized live slot}"
test ! -e gpu/STAGE1_VERDICT.json
sha256sum --quiet -c PREREG_SHA256SUMS
sha256sum --quiet -c SHA256SUMS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TRITON_INTERPRET TRITON_FORCE_DISABLE_FP_FUSION
exec timeout --signal=KILL 300s "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B run_door45_gpu_bench.py --device cuda
