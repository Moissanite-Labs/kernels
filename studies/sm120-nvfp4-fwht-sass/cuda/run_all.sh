#!/usr/bin/env bash
set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${STAGE_DIR}/out"
mkdir -p "${OUT_DIR}"

# Ensure primary CUDA toolkit (default /usr/local/cuda) and ncu are on PATH without downgrading
for p in /opt/nvidia/nsight-compute/* /usr/local/cuda/bin; do
    if [ -d "$p" ]; then
        export PATH="$p:$PATH"
    fi
done

echo "=== 1. HARDWARE & TOOLCHAIN INVENTORY ==="
{
    echo "DATE_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "UNAME=$(uname -a)"
    echo "--- nvidia-smi ---"
    nvidia-smi
    echo "--- nvidia-smi csv ---"
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max --format=csv
    echo "--- nvcc ---"
    nvcc --version
    echo "--- cuobjdump ---"
    cuobjdump --version
    echo "--- ncu ---"
    which ncu || true
    ncu --version || sudo ncu --version || true
    echo "--- gcc ---"
    gcc --version | head -n 2
    echo "--- cuda headers ---"
    ls -la /usr/local/cuda/include/cuda_fp4.h /usr/local/cuda/include/cuda_fp8.h 2>&1 || true
} > "${OUT_DIR}/hardware_toolchain.txt" 2>&1

cat "${OUT_DIR}/hardware_toolchain.txt" | head -n 45

# Detect exact GPU compute capability (e.g., 12.0 -> sm_120a or sm_120, 10.0 -> sm_100a)
CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
CC_NUM="${CC_RAW/./}"
ARCH_FLAG="sm_${CC_NUM}a"

echo "Detected compute_cap=${CC_RAW} -> testing arch=${ARCH_FLAG}"
if nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" "${STAGE_DIR}/probe_sm120_fp4_mma.cu" -o "${OUT_DIR}/probe_fp4" 2>"${OUT_DIR}/probe_build.log"; then
    echo "ARCH_SELECTED=${ARCH_FLAG}" | tee "${OUT_DIR}/arch_selected.txt"
else
    ARCH_FLAG="sm_${CC_NUM}"
    echo "Fallback to arch=${ARCH_FLAG}"
    nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" "${STAGE_DIR}/probe_sm120_fp4_mma.cu" -o "${OUT_DIR}/probe_fp4" 2>>"${OUT_DIR}/probe_build.log"
    echo "ARCH_SELECTED=${ARCH_FLAG}" | tee "${OUT_DIR}/arch_selected.txt"
fi

"${OUT_DIR}/probe_fp4" | tee "${OUT_DIR}/probe_fp4_run.txt"
cuobjdump --dump-sass "${OUT_DIR}/probe_fp4" > "${OUT_DIR}/sass_probe_fp4.txt"

echo "=== 2. COMPILE EXPERIMENT A & B BINARIES ==="
nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v \
    "${STAGE_DIR}/nvfp4_fwht_bench.cu" -o "${OUT_DIR}/nvfp4_fwht_bench" \
    2>&1 | tee "${OUT_DIR}/ptxas_nvfp4_fwht_bench.txt"

nvcc -O0 -fmad=false -std=c++17 -arch="${ARCH_FLAG}" -DMODE_TAG=\"strict_nofma_O0\" -Xptxas=-v \
    "${STAGE_DIR}/sass_fma_cliff_hunter.cu" -o "${OUT_DIR}/diff_strict_nofma" \
    2>&1 | tee "${OUT_DIR}/ptxas_diff_strict_nofma.txt"

nvcc -O3 -fmad=true -std=c++17 -arch="${ARCH_FLAG}" -DMODE_TAG=\"default_fma_O3\" -Xptxas=-v \
    "${STAGE_DIR}/sass_fma_cliff_hunter.cu" -o "${OUT_DIR}/diff_default_fma" \
    2>&1 | tee "${OUT_DIR}/ptxas_diff_default_fma.txt"

nvcc -O3 --use_fast_math -std=c++17 -arch="${ARCH_FLAG}" -DMODE_TAG=\"fastmath_O3\" -Xptxas=-v \
    "${STAGE_DIR}/sass_fma_cliff_hunter.cu" -o "${OUT_DIR}/diff_fastmath" \
    2>&1 | tee "${OUT_DIR}/ptxas_diff_fastmath.txt"

nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -DMODE_TAG=\"lowprec_hw\" -DRUN_LOWPREC=1 -Xptxas=-v \
    "${STAGE_DIR}/sass_fma_cliff_hunter.cu" -o "${OUT_DIR}/diff_lowprec" \
    2>&1 | tee "${OUT_DIR}/ptxas_diff_lowprec.txt"

gcc -O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror \
    "${STAGE_DIR}/../oracle/cpu_exact_oracle.c" -o "${OUT_DIR}/cpu_exact_oracle"

echo "=== 3. DUMP SASS VIA CUOBJDUMP ==="
cuobjdump --dump-sass "${OUT_DIR}/nvfp4_fwht_bench" > "${OUT_DIR}/sass_nvfp4_fwht_bench.txt"
cuobjdump --dump-sass "${OUT_DIR}/diff_strict_nofma" > "${OUT_DIR}/sass_diff_strict_nofma.txt"
cuobjdump --dump-sass "${OUT_DIR}/diff_default_fma" > "${OUT_DIR}/sass_diff_default_fma.txt"
cuobjdump --dump-sass "${OUT_DIR}/diff_fastmath" > "${OUT_DIR}/sass_diff_fastmath.txt"
cuobjdump --dump-sass "${OUT_DIR}/diff_lowprec" > "${OUT_DIR}/sass_diff_lowprec.txt"

echo "=== 4. START 10 HZ NVML POWER TELEMETRY & RUN EXPERIMENT A + B ==="
PHASE_FILE="${OUT_DIR}/phase.txt"
echo "warmup_init" > "${PHASE_FILE}"
python3 "${STAGE_DIR}/nvml_power_logger.py" \
    --csv "${OUT_DIR}/nvml_power_10hz.csv" \
    --summary "${OUT_DIR}/nvml_summary.json" \
    --phase-file "${PHASE_FILE}" \
    --hz 10.0 &
NVML_PID=$!
trap 'kill -TERM "${NVML_PID}" 2>/dev/null || true' EXIT

sleep 1.0

echo "--- Experiment A: Wilkinson Tube Contraction & Argmax Sign-Flip Accuracy ---"
"${OUT_DIR}/nvfp4_fwht_bench" --mode accuracy --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/accuracy_results.json" \
    | tee "${OUT_DIR}/accuracy_stdout.txt"

echo "--- Experiment A: Sustained Transform-Tax & Energy Microbenchmark ---"
"${OUT_DIR}/nvfp4_fwht_bench" --mode bench --iters 500 --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/bench_results.json" \
    | tee "${OUT_DIR}/bench_stdout.txt"

echo "--- Experiment B: 12,000-Case Compiler SASS/FMA Silent Sign-Flip Hunter ---"
echo "exp_b_differential" > "${PHASE_FILE}"
"${OUT_DIR}/cpu_exact_oracle" "${OUT_DIR}/signs_exact_i128.bin" "${OUT_DIR}/signs_cpu_ieee_nofma.bin"
"${OUT_DIR}/diff_strict_nofma" --out "${OUT_DIR}/diff_strict_nofma.json" --signs-out "${OUT_DIR}/signs_strict_nofma.bin" | tee -a "${OUT_DIR}/diff_stdout.txt"
"${OUT_DIR}/diff_default_fma"  --out "${OUT_DIR}/diff_default_fma.json"  --signs-out "${OUT_DIR}/signs_default_fma.bin"  | tee -a "${OUT_DIR}/diff_stdout.txt"
"${OUT_DIR}/diff_fastmath"     --out "${OUT_DIR}/diff_fastmath.json"     --signs-out "${OUT_DIR}/signs_fastmath.bin"     | tee -a "${OUT_DIR}/diff_stdout.txt"
"${OUT_DIR}/diff_lowprec"      --out "${OUT_DIR}/diff_lowprec.json"                                                     | tee -a "${OUT_DIR}/diff_stdout.txt"

sleep 0.5
echo "nvml_stop" > "${PHASE_FILE}"
kill -TERM "${NVML_PID}" 2>/dev/null || true
wait "${NVML_PID}" 2>/dev/null || true
trap - EXIT

echo "=== 5. ROOT NSIGHT COMPUTE (ncu) HARDWARE COUNTER PROFILING ==="
NCU_BIN="$(which ncu 2>/dev/null || find /usr/local /opt/nvidia -name ncu -type f 2>/dev/null | head -n 1 || true)"
echo "NCU_BIN=${NCU_BIN}" | tee "${OUT_DIR}/ncu_status.txt"
if [ -n "${NCU_BIN}" ]; then
    NCU_METRICS="gpu__time_duration.sum,launch__registers_per_thread,launch__shared_mem_per_block_static,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,sm__inst_executed.sum,sm__sass_inst_executed_op_fp32_pred_on.sum,sm__sass_inst_executed_op_fp16_pred_on.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,l1tex__t_bytes.sum,lts__t_bytes.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed"
    set +e
    sudo "${NCU_BIN}" --csv --page raw --metrics "${NCU_METRICS}" \
        --kernel-name-base demangled \
        "${OUT_DIR}/nvfp4_fwht_bench" --mode ncu > "${OUT_DIR}/ncu_raw.csv" 2> "${OUT_DIR}/ncu_raw_stderr.txt"
    NCU_RAW_RC=$?
    sudo "${NCU_BIN}" --csv --set basic \
        --kernel-name-base demangled \
        "${OUT_DIR}/nvfp4_fwht_bench" --mode ncu > "${OUT_DIR}/ncu_details.csv" 2> "${OUT_DIR}/ncu_details_stderr.txt"
    NCU_DET_RC=$?
    set -e
    echo "NCU_RAW_RC=${NCU_RAW_RC} NCU_DET_RC=${NCU_DET_RC}" | tee -a "${OUT_DIR}/ncu_status.txt"
else
    echo "NCU_NOT_FOUND=1" | tee -a "${OUT_DIR}/ncu_status.txt"
fi

# Remove ELF binaries from out/ so copied artifacts are pure receipts/text/json/csv
rm -f "${OUT_DIR}/probe_fp4" "${OUT_DIR}/nvfp4_fwht_bench" "${OUT_DIR}/diff_strict_nofma" \
      "${OUT_DIR}/diff_default_fma" "${OUT_DIR}/diff_fastmath" "${OUT_DIR}/diff_lowprec" \
      "${OUT_DIR}/cpu_exact_oracle"

echo "=== 6. PARSE ALL ARTIFACTS & GENERATE SHA256SUMS ==="
python3 "${STAGE_DIR}/parse_ncu_sass.py" "${OUT_DIR}"
echo "REMOTE_RUN_COMPLETE=1"
