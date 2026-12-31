#!/usr/bin/env bash
set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${STAGE_DIR}/out"
mkdir -p "${OUT_DIR}"

for p in /opt/nvidia/nsight-compute/* /usr/local/cuda/bin; do
    if [ -d "$p" ]; then
        export PATH="$p:$PATH"
    fi
done

echo "=== 1. HARDWARE & TOOLCHAIN INVENTORY ==="
{
    echo "DATE_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "UNAME=$(uname -s) <redacted-host> $(uname -r) $(uname -v) $(uname -m) $(uname -o)"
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
    ls -la /usr/local/cuda/include/cuda_fp4.h /usr/local/cuda/include/cuda_fp8.h /usr/local/cuda/include/cublasLt.h 2>&1 || true
} > "${OUT_DIR}/hardware_toolchain.txt" 2>&1

head -n 40 "${OUT_DIR}/hardware_toolchain.txt"

CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
CC_NUM="${CC_RAW/./}"
ARCH_FLAG="sm_${CC_NUM}a"

echo "=== 2. COMPILE FUSED JOINT1B x 4/6 DUAL-PROJECTION GEMV SUITE (${ARCH_FLAG}) ==="
cd "${STAGE_DIR}"
if ! nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v -Xcompiler -ffp-contract=off \
    fused_joint1b46_gemv_bench.cu -o "${OUT_DIR}/fused_joint1b46_gemv_bench" \
    -lcublas -lcublasLt \
    > "${OUT_DIR}/ptxas_fused_joint1b46_gemv_bench.txt" 2>&1; then
    echo "Fallback to sm_${CC_NUM}"
    ARCH_FLAG="sm_${CC_NUM}"
    nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v -Xcompiler -ffp-contract=off \
        fused_joint1b46_gemv_bench.cu -o "${OUT_DIR}/fused_joint1b46_gemv_bench" \
        -lcublas -lcublasLt \
        > "${OUT_DIR}/ptxas_fused_joint1b46_gemv_bench.txt" 2>&1
fi
echo "ARCH_SELECTED=${ARCH_FLAG}" | tee "${OUT_DIR}/arch_selected.txt"
cat "${OUT_DIR}/ptxas_fused_joint1b46_gemv_bench.txt"

echo "=== 3. DUMP SASS VIA CUOBJDUMP ==="
cuobjdump --dump-sass "${OUT_DIR}/fused_joint1b46_gemv_bench" > "${OUT_DIR}/sass_fused_joint1b46_gemv_bench.txt"

echo "=== 4. START 10 HZ NVML LOGGER & RUN VERIFY + COLD-RING 5-ARM BENCH ==="
PHASE_FILE="${OUT_DIR}/phase.txt"
echo "warmup_init" > "${PHASE_FILE}"
python3 -I -B "${STAGE_DIR}/nvml_power_logger.py" \
    --csv "${OUT_DIR}/nvml_power_10hz.csv" \
    --summary "${OUT_DIR}/nvml_summary.json" \
    --phase-file "${PHASE_FILE}" \
    --hz 10.0 &
NVML_PID=$!
trap 'kill -TERM "${NVML_PID}" 2>/dev/null || true' EXIT

sleep 1.0

echo "--- Exactness & 0-Shared-Code CPU/GPU FP64 + TubeGuard LM-Head Verification ---"
echo "verify_all_shapes" > "${PHASE_FILE}"
"${OUT_DIR}/fused_joint1b46_gemv_bench" --mode verify --out "${OUT_DIR}/fused_verify.json"

echo "--- Sustained Cold-Ring 5-Arm Decode GEMV + LM-Head Benchmark & 10 Hz NVML ---"
"${OUT_DIR}/fused_joint1b46_gemv_bench" --mode bench --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/fused_bench.json"

sleep 0.5
echo "nvml_stop" > "${PHASE_FILE}"
kill -TERM "${NVML_PID}" 2>/dev/null || true
wait "${NVML_PID}" 2>/dev/null || true
trap - EXIT

echo "=== 5. ROOT NSIGHT COMPUTE (ncu) PROFILING ==="
NCU_BIN="$(which ncu 2>/dev/null || find /usr/local /opt/nvidia -name ncu -type f 2>/dev/null | head -n 1 || true)"
echo "NCU_BIN=${NCU_BIN}" | tee "${OUT_DIR}/ncu_status.txt"
if [ -n "${NCU_BIN}" ]; then
    NCU_METRICS="gpu__time_duration.sum,launch__registers_per_thread,launch__registers_per_thread_allocated,launch__shared_mem_per_block_static,launch__shared_mem_per_block_dynamic,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,sm__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed"
    cd "${OUT_DIR}"
    set +e
    sudo "${NCU_BIN}" --profile-from-start off --csv --page raw --metrics "${NCU_METRICS}" \
        --kernel-name-base demangled \
        ./fused_joint1b46_gemv_bench --mode ncu \
        > "${OUT_DIR}/ncu_fused_raw.csv" 2> "${OUT_DIR}/ncu_fused_stderr.txt"
    RC_NCU=$?
    set -e
    echo "NCU_RC_FUSED=${RC_NCU}" | tee -a "${OUT_DIR}/ncu_status.txt"
    if [ "${RC_NCU}" -eq 0 ]; then
        rm -f "${OUT_DIR}/ncu_fused_stderr.txt"
    else
        cat "${OUT_DIR}/ncu_fused_stderr.txt" || true
    fi
else
    echo "NCU_NOT_FOUND=1" | tee -a "${OUT_DIR}/ncu_status.txt"
fi

# Remove ELF binary and temporary phase file before parsing & hashing
rm -f "${OUT_DIR}/fused_joint1b46_gemv_bench" \
      "${OUT_DIR}/phase.txt"

echo "=== 6. PARSE ALL ARTIFACTS & GENERATE SHA256SUMS ==="
python3 -I -B "${STAGE_DIR}/parse_telemetry.py" "${OUT_DIR}"
ls -lh "${OUT_DIR}"
echo "REMOTE_RUN_COMPLETE=1"
