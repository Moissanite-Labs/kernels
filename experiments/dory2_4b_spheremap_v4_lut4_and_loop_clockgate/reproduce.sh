#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PREVIOUS="${PREVIOUS:-$HOME/hf-releases/dory-2.0-4b-spheremap-v3-lut4}"
export STAGE="${STAGE:-$HOME/hf-releases/dory-2.0-4b-spheremap-v4-lut4}"
[[ "$(realpath -m "$STAGE")" == "$(realpath "$HOME/hf-releases")/"* ]] || { echo "Output must stay in the local release tree."; exit 1; }
export SOURCE="${SOURCE:-$HOME/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be}"
p="${PYTHON:-python3}"
[[ ! -e "$STAGE" ]] || { echo 'Use a fresh output directory.'; exit 1; }
mkdir -p "$STAGE/.work"
"$p" -I -B src/portable.py
./stage.sh evaluate bf16 full
./stage.sh quantize pure_adaptive
./stage.sh quantize protected_6down
(cd results && "$p" -I -B ../src/inventory.py)
./stage.sh parity shapes
./stage.sh packing_check ordered
./stage.sh rank validation
./stage.sh quantize recurrent_protected
for arm in pure_adaptive protected_6down recurrent_protected; do
    ./stage.sh evaluate "$arm" 16384
done
./stage.sh evaluate v3 full
(cd results && "$p" -I -B ../src/select_candidate.py)
./stage.sh evaluate v4 full
./stage.sh clockgate split
./stage.sh decode interleaved
./stage.sh components profile
./stage.sh reload_check anchor
./stage.sh reload_check cold
(cd results && "$p" -I -B ../src/report.py)
"$p" -I -B src/verify.py
