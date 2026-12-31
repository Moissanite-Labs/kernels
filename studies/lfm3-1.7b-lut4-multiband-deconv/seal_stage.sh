#!/bin/bash
# Generic staged-release check: hygiene, CPU tests, and manifest seal.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
p="${PYTHON_BIN:-python3}"
rel="${1:-}"
if [[ -n "$rel" ]]; then
    test ! -e "$rel/__pycache__"
    for name in normal optimized warnings; do
        case $name in
            normal) opts=(-I -B);;
            optimized) opts=(-I -O -B);;
            warnings) opts=(-I -B -W error);;
        esac
        echo "test_cpu.py $name"
        "$p" "${opts[@]}" "$rel/test_cpu.py"
    done
fi
find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
sha256sum SHA256SUMS
