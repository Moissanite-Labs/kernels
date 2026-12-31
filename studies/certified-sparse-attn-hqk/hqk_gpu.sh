#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
log=$(mktemp)
trap 'rm -f "$log"' EXIT
time env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 python3 -I -B "$HOME/Projects/expedition/scripts/host_resource_guard.py" --exec --min-mem-gib 10 --require-gpu-idle --timeout-seconds 300 -- "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B hqk_bench.py 2>&1 | tee "$log"
rc=$?
for i in {1..20}; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if [[ $used =~ ^[0-9]+$ ]] && ((used < 50)) && [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
        echo "POST_EXIT_VRAM_MIB=$used"
        grep -qx 'memory_allocated = 0' "$log" || exit 1
        exit "$rc"
    fi
    sleep .25
done
nvidia-smi
exit 1
