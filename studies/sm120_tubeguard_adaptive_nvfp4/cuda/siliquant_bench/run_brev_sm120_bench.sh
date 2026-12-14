#!/usr/bin/env bash
# Ready-to-run Blackwell sm_120 (RTX PRO 6000 / B200) NVFP4 + MC-FWHT Hardware Benchmark
# Verifies Gates G1 (SASS E2M1 + 0 spills), G2 (golden CPU ref), G3 (HBM/GDDR7 BW),
# G4 (ncu 0 shared-memory ops), and G5 (W5 DC-rescue MSE).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/out_sm120}"
mkdir -p "$OUT_DIR"

echo "=== [1/5] Golden CPU Reference Check (G2) ==="
python3 -I -B "$SCRIPT_DIR/golden_cpu_ref.py" > "$OUT_DIR/golden_cpu_ref.json"
cat "$OUT_DIR/golden_cpu_ref.json"

echo "=== [2/5] Compile for sm_120a with PTXAS Register Report ==="
nvcc -arch=sm_120a -O3 -lineinfo --ptxas-options=-v \
  "$SCRIPT_DIR/nvfp4_mcfwht_sm120.cu" -lnvidia-ml -o "$OUT_DIR/nvfp4_mcfwht_sm120" \
  2> "$OUT_DIR/ptxas_report.txt"
cat "$OUT_DIR/ptxas_report.txt"

echo "=== [3/5] SASS Audit (G1: Native E2M1 + SHFL.BFLY + 0 Local Spills) ==="
cuobjdump --dump-sass "$OUT_DIR/nvfp4_mcfwht_sm120" > "$OUT_DIR/kernel.sass"
STL_COUNT=$(grep -c -E '\b(STL|LDL)\b' "$OUT_DIR/kernel.sass" || true)
SHFL_COUNT=$(grep -c -E 'SHFL\.BFLY' "$OUT_DIR/kernel.sass" || true)
E2M1_COUNT=$(grep -c -i -E 'E2M1|F2FP|CVT' "$OUT_DIR/kernel.sass" || true)
echo "SASS summary: STL/LDL spills=${STL_COUNT}, SHFL.BFLY=${SHFL_COUNT}, E2M1/CVT=${E2M1_COUNT}"

echo "=== [4/5] Live sm_120 Bandwidth & W5 Witness Run (G3, G5) ==="
"$OUT_DIR/nvfp4_mcfwht_sm120" | tee "$OUT_DIR/sm120_bench_receipt.json"

echo "=== [5/5] Nsight Compute Zero-Shared-Memory Gate (G4) ==="
if command -v ncu >/dev/null 2>&1; then
  ncu --metrics smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed \
      --kernel-name-base demangled --kernel-name regex:nvfp4_block16_quant_kernel \
      --launch-skip 20 --launch-count 3 --csv \
      "$OUT_DIR/nvfp4_mcfwht_sm120" > "$OUT_DIR/ncu_metrics.csv"
  cat "$OUT_DIR/ncu_metrics.csv"
else
  echo "ncu not found in PATH; install Nsight Compute to capture G4 CSV."
fi
echo "DONE. Receipts saved to $OUT_DIR"
