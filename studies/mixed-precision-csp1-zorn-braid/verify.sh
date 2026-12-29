#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TRITON_INTERPRET TRITON_FORCE_DISABLE_FP_FUSION
sha256sum --quiet -c SHA256SUMS
flock /tmp/csp1-zorn-braid-py.lock python3 -I -B r4.py
sha256sum --quiet -c SHA256SUMS
