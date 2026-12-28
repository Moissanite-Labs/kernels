#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/results"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TRITON_DEFAULT_FP_FUSION=1
export PYTHON="$HOME/.venvs/aletheia-gpu/bin/python3" GPU_SMI="$(command -v nvidia-smi)"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
unset TRITON_INTERPRET
name="$1-$2"
test ! -e "$name.nvml.json"
rc=0
time env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 python3 -I -B "$HOME/.gemini/config/plugins/aletheia-research/scripts/host_resource_guard.py" --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 900 -- "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B ../src/launch.py "$@" || rc=$?
sleep 1
mib=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
echo "post-exit $mib MiB"
[[ $mib =~ ^[0-9]+$ && $mib -lt 50 ]] || exit 1
if [[ -f "$name.nvml.json" ]]; then echo "$mib" > "$name.mib"; fi
exit "$rc"
