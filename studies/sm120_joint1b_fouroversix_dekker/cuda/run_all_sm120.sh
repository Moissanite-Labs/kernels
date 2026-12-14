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
    ls -la /usr/local/cuda/include/cuda_fp4.h /usr/local/cuda/include/cuda_fp8.h 2>&1 || true
} > "${OUT_DIR}/hardware_toolchain.txt" 2>&1

head -n 40 "${OUT_DIR}/hardware_toolchain.txt"

CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
CC_NUM="${CC_RAW/./}"
ARCH_FLAG="sm_${CC_NUM}a"

echo "=== 2. COMPILE FAMILY 1 (Joint1b x 4/6) & FAMILY 2 (Equivariant Dekker det2x2) (${ARCH_FLAG}) ==="
cd "${STAGE_DIR}"
if ! nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v -Xcompiler -ffp-contract=off \
    joint1b_fouroversix_nvfp4_bench.cu -o "${OUT_DIR}/joint1b_fouroversix_nvfp4_bench" \
    > "${OUT_DIR}/ptxas_joint1b_fouroversix_nvfp4_bench.txt" 2>&1; then
    ARCH_FLAG="sm_${CC_NUM}"
    echo "Fallback arch=${ARCH_FLAG}"
    nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v -Xcompiler -ffp-contract=off \
        joint1b_fouroversix_nvfp4_bench.cu -o "${OUT_DIR}/joint1b_fouroversix_nvfp4_bench" \
        > "${OUT_DIR}/ptxas_joint1b_fouroversix_nvfp4_bench.txt" 2>&1
fi
echo "ARCH_SELECTED=${ARCH_FLAG}" | tee "${OUT_DIR}/arch_selected.txt"
cat "${OUT_DIR}/ptxas_joint1b_fouroversix_nvfp4_bench.txt"

nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v -Xcompiler -ffp-contract=off \
    dekker_equivariant_det2x2_bench.cu -o "${OUT_DIR}/dekker_equivariant_det2x2_bench" \
    > "${OUT_DIR}/ptxas_dekker_equivariant_det2x2_bench.txt" 2>&1
cat "${OUT_DIR}/ptxas_dekker_equivariant_det2x2_bench.txt"

echo "=== 3. DUMP SASS VIA CUOBJDUMP ==="
cuobjdump --dump-sass "${OUT_DIR}/joint1b_fouroversix_nvfp4_bench" > "${OUT_DIR}/sass_joint1b_fouroversix_nvfp4_bench.txt"
cuobjdump --dump-sass "${OUT_DIR}/dekker_equivariant_det2x2_bench" > "${OUT_DIR}/sass_dekker_equivariant_det2x2_bench.txt"

echo "=== 4. START 10 HZ NVML LOGGER & RUN ALL VERIFY + ACCURACY + BENCH SUITES ==="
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

echo "--- Family 1: Joint1b x 4/6 Codec + 5-Kernel Bit-Exact Parity + Walsh Trap ---"
echo "j1b_verify" > "${PHASE_FILE}"
"${OUT_DIR}/joint1b_fouroversix_nvfp4_bench" --mode verify --out "${OUT_DIR}/joint1b_verify.json"

echo "--- Family 1: 8 Activation Regimes + Walsh Trap Accuracy (5 Kernels + 3-Seed Null) ---"
"${OUT_DIR}/joint1b_fouroversix_nvfp4_bench" --mode accuracy --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/joint1b_accuracy.json"

echo "--- Family 1: 8192x4096 Sustained Throughput & 10 Hz NVML ---"
"${OUT_DIR}/joint1b_fouroversix_nvfp4_bench" --mode bench --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/joint1b_bench.json" \
    > "${OUT_DIR}/joint1b_bench_stdout.txt"

echo "--- Family 2: Equivariant Dekker det2x2 1,000,000 FP32 + 1,000,000 FP64 Verification ---"
"${OUT_DIR}/dekker_equivariant_det2x2_bench" --mode verify --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/dekker_verify.json"

echo "--- Family 2: Equivariant Dekker det2x2 8,388,608-Pair Sustained Latency & 10 Hz NVML ---"
"${OUT_DIR}/dekker_equivariant_det2x2_bench" --mode bench --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/dekker_bench.json" \
    > "${OUT_DIR}/dekker_bench_stdout.txt"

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
    sudo "${NCU_BIN}" --csv --page raw --metrics "${NCU_METRICS}" \
        --kernel-name-base demangled \
        ./joint1b_fouroversix_nvfp4_bench --mode ncu \
        > "${OUT_DIR}/ncu_joint1b_raw.csv" 2> "${OUT_DIR}/ncu_joint1b_stderr.txt"
    RC_J1B=$?

    sudo "${NCU_BIN}" --csv --page raw --metrics "${NCU_METRICS}" \
        --kernel-name-base demangled \
        ./dekker_equivariant_det2x2_bench --mode ncu \
        > "${OUT_DIR}/ncu_dekker_raw.csv" 2> "${OUT_DIR}/ncu_dekker_stderr.txt"
    RC_DEK=$?
    set -e
    echo "NCU_RC_J1B=${RC_J1B} NCU_RC_DEK=${RC_DEK}" | tee -a "${OUT_DIR}/ncu_status.txt"
    if [ "${RC_J1B}" -eq 0 ]; then
        rm -f "${OUT_DIR}/ncu_joint1b_stderr.txt"
    else
        cat "${OUT_DIR}/ncu_joint1b_stderr.txt" || true
    fi
    if [ "${RC_DEK}" -eq 0 ]; then
        rm -f "${OUT_DIR}/ncu_dekker_stderr.txt"
    else
        cat "${OUT_DIR}/ncu_dekker_stderr.txt" || true
    fi
else
    echo "NCU_NOT_FOUND=1" | tee -a "${OUT_DIR}/ncu_status.txt"
fi

# Remove ELF binaries and temporary stdout/phase files before parsing & hashing
rm -f "${OUT_DIR}/joint1b_fouroversix_nvfp4_bench" \
      "${OUT_DIR}/dekker_equivariant_det2x2_bench" \
      "${OUT_DIR}/joint1b_bench_stdout.txt" \
      "${OUT_DIR}/dekker_bench_stdout.txt" \
      "${OUT_DIR}/phase.txt"

echo "=== 6. PARSE ALL ARTIFACTS & GENERATE SHA256SUMS ==="
python3 -I -B "${STAGE_DIR}/parse_telemetry.py" "${OUT_DIR}"
ls -lh "${OUT_DIR}"
echo "REMOTE_RUN_COMPLETE=1"
