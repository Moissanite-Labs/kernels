#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TRITON_INTERPRET TRITON_FORCE_DISABLE_FP_FUSION
sha256sum --quiet -c PREREG_SHA256SUMS
flock /tmp/door45-py.lock "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B r4_45.py
sha256sum --quiet -c PREREG_SHA256SUMS
