#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../replays
for size in 0.5B 1.5B 3B; do
    ./gpu.sh trajectories.py "$size" > "../decode-$size.log" 2>&1
done
./gpu.sh bench_real_models.py > ../speed.log 2>&1
"$HOME/.venvs/aletheia-gpu/bin/python3" -I -B head_roles.py
./gpu.sh intervene.py > ../intervention.log 2>&1
for size in 0.5B 1.5B 3B; do
    ./gpu.sh corpus.py "$size" 4096 > "../corpus-$size.log" 2>&1
done
