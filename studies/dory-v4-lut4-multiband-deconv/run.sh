#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python3}"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HYBRID_ROOT="${DORY_BASELINE_DIR:-${HYBRID_ROOT:-baseline/Dory-2.0-4B-SphereMap-v4-LUT4}}" HYBRID_RUNTIME=dory_lut4_v4
: "${NVML_MODULE:=}"
unset TRITON_INTERPRET
export TMPDIR="${TMPDIR:-$(dirname "$(realpath .)")/work}"
mkdir -p "$TMPDIR"
export TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torch" NATIVE_LIB="$TMPDIR/kernels.so"
out="${1:-results}"
stage="${2:-all}"
mkdir -p "$out"
function guarded_run() {
    local rc=0
    local command=(experiment.py "$out" "$1")
    if [[ "$1" == tiling_probe ]]; then command=(tiling_probe.py); fi
    if [[ -n "${HOST_RESOURCE_GUARD:-}" ]]; then
        time env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python3 -I -B "$HOST_RESOURCE_GUARD" --wait-seconds 600 --exec --min-mem-gib 10 --require-gpu-idle --timeout-seconds 1200 -- "$PYTHON" -I -B "${command[@]}" || rc=$?
    else
        time env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$PYTHON" -I -B "${command[@]}" || rc=$?
    fi
    for attempt in {1..20}; do
        sleep 1
        read -r mib util < <(nvidia-smi --id=0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
        if (( mib < 50 && util == 0 )); then
            echo "post-exit $mib MiB $util %"
            if (( rc == 0 )); then
                echo "$mib" > "$out/$1.post_exit_mib"
            fi
            return "$rc"
        fi
    done
    return 1
}
export HF_DATASETS_OFFLINE=1 HF_MODULES_CACHE="$TMPDIR/modules" TRITON_HOME="$TMPDIR" TORCH_HOME="$TMPDIR/torchhome"
if [[ ! -e "$out/pre.json" ]]; then
    "$PYTHON" -I -B fingerprint.py > "$TMPDIR/pre.json"
    mv "$TMPDIR/pre.json" "$out/pre.json"
fi
if [[ ! -e "$out/protocol.sha256" ]]; then sha256sum protocol.md > "$out/protocol.sha256"; fi
if [[ "$stage" == pre ]]; then exit 0; fi
sha256sum -c "$out/protocol.sha256"
if [[ "$stage" == release ]]; then
    test "$out" = results
    sha256sum -c SHA256SUMS > "${TMPDIR}/before_release.log"
    "$PYTHON" -I -B fingerprint.py > "$TMPDIR/current.json"
    cmp "$out/pre.json" "$TMPDIR/current.json"
    ./build.sh "$NATIVE_LIB" lens final
    guarded_run release
fi
if [[ "$stage" == tiling_probe ]]; then
    guarded_run tiling_probe
fi
if [[ "$stage" == cold ]]; then
    test "$out" = results
    test -s "$out/release.json"
    guarded_run cold
fi
if [[ "$stage" == all || "$stage" == trace ]]; then guarded_run trace; fi
if [[ "$stage" == all || "$stage" == measure || "$stage" == fit || "$stage" == small ]]; then
    ./build.sh "$NATIVE_LIB" lens final
    if [[ "$stage" != small ]]; then guarded_run fit; fi
    if [[ "$stage" != fit ]]; then guarded_run small; fi
fi
"$PYTHON" -I -B fingerprint.py > "$out/post.json"
cmp "$out/pre.json" "$out/post.json"
