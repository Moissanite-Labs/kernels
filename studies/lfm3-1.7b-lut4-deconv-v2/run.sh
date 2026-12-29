#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PYTHON_BIN:?}" "${LFM3_BASE_MODEL:?}" "${CORPUS_CACHE_DIR:?}" "${WORK_CACHE_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
invoke() {
    if [[ -n "${PROCESS_RUNNER:-}" ]]; then
        "$PROCESS_RUNNER" "$@"
    else
        "$PYTHON_BIN" -I -B -u "$@"
    fi
}
case "${1:-}" in
    calibrate)
        test ! -e results/freeze.sha256
        invoke start.py
        for stage in scalar adaptive second; do
            invoke sequential.py "$stage"
        done
        invoke choose.py
        invoke freeze.py
        ;;
    evaluate)
        invoke evaluate.py
        invoke audit.py
        invoke candidate.py
        invoke cold.py reload
        for trial in 1_A 1_BEST 2_BEST 2_A 3_A 3_BEST; do
            invoke cold.py "decode_$trial"
        done
        invoke parity.py
        ;;
    verify)
        invoke test_invariants.py
        invoke -O test_invariants.py
        invoke -W error test_invariants.py
        ;;
    *) echo "Usage: bash run.sh calibrate|evaluate|verify"; exit 2 ;;
esac
