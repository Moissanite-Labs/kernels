#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export TRITON_DEFAULT_FP_FUSION=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
p="$HOME/.venvs/aletheia-gpu/bin/python3"
check_gpu() {
  local used
  for i in {1..20}; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ $used =~ ^[0-9]+$ ]] && ((used < 50)) && [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
      echo "POST_EXIT_VRAM_MIB=$used"
      return
    fi
    sleep .25
  done
  nvidia-smi
  exit 1
}
trap check_gpu EXIT
"$p" -I -B "$HOME/Projects/expedition/scripts/host_resource_guard.py" --exec --pool heavy --require-gpu-idle --max-gpu-mib 50 --wait-seconds 900 --timeout-seconds 3600 -- "$p" -I -B -u "$@"
