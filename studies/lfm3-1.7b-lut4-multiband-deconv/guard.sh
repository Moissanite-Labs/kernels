#!/bin/bash
# Optional standalone wrapper for single-process GPU stages.
# Uses ${PYTHON_BIN:-python3}; sets memory and thread hygiene env vars.
set -eu
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
cd "$(dirname "$0")"
p="${PYTHON_BIN:-python3}"
"$p" -I -B -u "$@"
