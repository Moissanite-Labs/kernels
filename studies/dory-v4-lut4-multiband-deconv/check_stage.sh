#!/usr/bin/env bash
# Run only after a successful release and a separate cold process.
set -euo pipefail
cd "$(dirname "$0")"
out="$(realpath results)"
dest="${DORY_STAGE_DIR:-staged/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv}"
test -s "$out/cold.json"
export PYTHON="${PYTHON:-python3}"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMPDIR:-$(dirname "$(realpath .)")/work}"
export TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda" TRITON_HOME="$TMPDIR"
cd "$dest"
rc=0
"$PYTHON" -I -B test_cpu.py > "$out/test_cpu.stdout" 2> "$out/test_cpu.stderr" || rc=$?
echo "$rc" > "$out/test_cpu.rc"
if ((rc)); then exit "$rc"; fi
if [[ -n "${HOST_RESOURCE_GUARD:-}" ]]; then
    python3 -I -B "$HOST_RESOURCE_GUARD" \
        --wait-seconds 600 --exec --min-mem-gib 10 --require-gpu-idle --timeout-seconds 1200 -- \
        "$PYTHON" -I -B verify_gpu.py --samples "$out/verify_gpu.samples.json" \
        > "$out/verify_gpu.stdout" 2> "$out/verify_gpu.stderr" || rc=$?
else
    "$PYTHON" -I -B verify_gpu.py --samples "$out/verify_gpu.samples.json" \
        > "$out/verify_gpu.stdout" 2> "$out/verify_gpu.stderr" || rc=$?
fi
echo "$rc" > "$out/verify_gpu.rc"
for attempt in {1..20}; do
    sleep 1
    read -r mib util < <(nvidia-smi --id=0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
    if ((mib < 50 && util == 0)); then
        echo "$mib" > "$out/verify_gpu.post_exit_mib"
        echo "post-exit $mib MiB $util %"
        exit "$rc"
    fi
done
exit 1
