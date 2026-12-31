#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/results"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
unset TRITON_INTERPRET
: "${PYTHON:?}" "${GPU_SMI:?}" "${RESOURCE_GUARD_SCRIPT:?}"
test ! -e "$1-$2.nvml.json"
time env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3 -I -B "$RESOURCE_GUARD_SCRIPT" --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 1800 -- bash -c '
rc=0
"$PYTHON" -I -B ../src/launch.py "$@" || rc=$?
sleep 1
mib=$("$GPU_SMI" --id=0 --query-gpu=memory.used --format=csv,noheader,nounits) || exit 1
echo "post-exit $mib MiB"
[[ $mib =~ ^[0-9]+$ && $mib -lt 50 ]] || exit 1
if [[ -f "$1-$2.nvml.json" ]]; then echo "$mib" > "$1-$2.mib"; fi
exit "$rc"' stage "$@"
