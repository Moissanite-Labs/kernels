#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
unset TRITON_INTERPRET
py="${PYTHON:-python3}"
guard="${RESOURCE_GUARD_SCRIPT:-}"
cd results
job="$1-$2"
for attempt in {1..900}; do
    rc=0
    log=$(mktemp)
    if [[ -n "$guard" ]]; then
        "$py" -I -B "$guard" --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 1800 -- "$py" -I -B -u ../src/launch.py "$@" 2>"$log" || rc=$?
    else
        "$py" -I -B -u ../src/launch.py "$@" 2>"$log" || rc=$?
    fi
    if grep -qE '^ERROR\[(HEAVY_LEAN_CONFLICT|POOL_FULL|HIGH_MEMORY_PRESSURE|COMPETING_HEAVY_LOADER|GPU_COMPUTE_BUSY|GPU_MEMORY_BUSY|INSUFFICIENT_CPU_RAM)' "$log"; then
        if ((attempt % 20 == 1)); then cat "$log" >&2; fi
        unlink "$log"
        sleep 2
        continue
    fi
    cat "$log" >&2
    unlink "$log"
    break
done
sleep 1
mib=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
echo "post-exit $mib MiB"
echo "$mib" > "$job.mib"
[[ $mib =~ ^[0-9]+$ && $mib -lt 50 ]]
exit "$rc"
