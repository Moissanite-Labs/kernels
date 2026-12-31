#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset TRITON_INTERPRET
py="${PYTHON:-python3}"
guard="${RESOURCE_GUARD_SCRIPT:-}"
export GPU_SMI="${GPU_SMI:?Set the board management CLI path}"
mkdir -p results
cd results
rc=0
if [[ -n "$guard" && "${RESOURCE_GUARD_ACTIVE:-0}" != 1 ]]; then
    python3 -I -B "$guard" --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 1800 -- "$py" -I -B ../src/launch.py "$@" || rc=$?
else
    "$py" -I -B ../src/launch.py "$@" || rc=$?
fi
sleep 1
mib=$("$GPU_SMI" --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
echo "post-exit $mib MiB"
[[ $mib =~ ^[0-9]+$ && $mib -le 10 ]] || exit 1
if [[ -f "$1-$2.nvml.json" ]]; then echo "$mib" > "$1-$2.mib"; fi
exit "$rc"
