#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="${PYTHON_BIN:-python3}"
for name in normal optimized warnings; do
    case $name in
        normal) opts=(-I -B);;
        optimized) opts=(-I -O -B);;
        warnings) opts=(-I -B -W error);;
    esac
    log="results/tests_$name.log"
    echo "python3 ${opts[*]} test_invariants.py" > "$log"
    "$P" "${opts[@]}" test_invariants.py >> "$log" 2>&1
    echo "RC=0" >> "$log"
done
find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
sha256sum SHA256SUMS
