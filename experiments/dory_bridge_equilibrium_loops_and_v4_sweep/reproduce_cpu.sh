#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=""
py="${PYTHON:-python3}"
sha256sum -c SHA256SUMS
"$py" -I -B src/replay.py
"$py" -I -O -B src/replay.py
"$py" -I -B -W error src/replay.py
