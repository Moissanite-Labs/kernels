#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
sha256sum -c PREREGISTRATION.sha256
if test -e results/raw; then echo 'Existing raw data. Replay only in a fresh staging directory.' >&2; exit 2; fi
mkdir -p results
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 > results/pre_mib.txt
set +e
PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -I -B train_trap5_rtx3080.py 2>&1 | tee results/guard.log
rc=${PIPESTATUS[0]}
set -e
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tee results/post_mib.txt
echo "$rc" > results/guard_exit.txt
test "$(cat results/post_mib.txt)" -lt 50
exit "$rc"
