#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset TRITON_INTERPRET
export SOURCE="${SOURCE:-$HOME/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be}"
export PREVIOUS="${PREVIOUS:-$HOME/hf-releases/dory-2.0-4b-spheremap-v3-lut4}"
export STAGE="${STAGE:-$HOME/hf-releases/dory-2.0-4b-spheremap-v4-lut4}"
[[ "$(realpath -m "$STAGE")" == "$(realpath "$HOME/hf-releases")/"* ]] || { echo "Output must stay in the local release tree."; exit 1; }
v="${PYTHON:-python3}"
job="$1-$2"
mkdir -p results
cd results
if [[ -n "${RESOURCE_GUARD_SCRIPT:-}" ]]; then
    export RESOURCE_GUARD_ACTIVE=1
    guard_prefix=("$v" -I -B "$RESOURCE_GUARD_SCRIPT" --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 3600 --)
else
    guard_prefix=()
fi
for attempt in {1..1800}; do
    rc=0
    log=$(mktemp)
    "${guard_prefix[@]}" "$v" -I -B -u ../src/launch.py "$@" 2> "$log" || rc=$?
    if grep -qE '^ERROR\[(HEAVY_LEAN_CONFLICT|POOL_FULL|HIGH_MEMORY_PRESSURE|COMPETING_HEAVY_LOADER|GPU_COMPUTE_BUSY|GPU_MEMORY_BUSY|INSUFFICIENT_CPU_RAM)' "$log"; then
        echo "Waiting for resources ($attempt)"
        rm "$log"
        sleep 2
        continue
    fi
    cat "$log" >&2
    rm "$log"
    break
done
sleep 1
mib=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
echo "post-exit $mib MiB"
echo "$mib" > "$job.mib"
[[ $mib =~ ^[0-9]+$ && $mib -lt 50 ]]
exit "$rc"
