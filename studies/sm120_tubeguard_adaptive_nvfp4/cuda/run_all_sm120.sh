#!/usr/bin/env bash
set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${STAGE_DIR}/out"
SILIQ_OUT="${OUT_DIR}/siliquant_out"
mkdir -p "${OUT_DIR}" "${SILIQ_OUT}"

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

head -n 45 "${OUT_DIR}/hardware_toolchain.txt"

CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
CC_NUM="${CC_RAW/./}"
ARCH_FLAG="sm_${CC_NUM}a"

echo "=== 2. COMPILE STUDY 1, STUDY 2, AND STUDY 3 (${ARCH_FLAG}) ==="
if ! nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v \
    "${STAGE_DIR}/tubeguard_top2_bench.cu" -o "${OUT_DIR}/tubeguard_top2_bench" \
    > "${OUT_DIR}/ptxas_tubeguard_top2_bench.txt" 2>&1; then
    ARCH_FLAG="sm_${CC_NUM}"
    echo "Fallback arch=${ARCH_FLAG}"
    nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v \
        "${STAGE_DIR}/tubeguard_top2_bench.cu" -o "${OUT_DIR}/tubeguard_top2_bench" \
        > "${OUT_DIR}/ptxas_tubeguard_top2_bench.txt" 2>&1
fi
echo "ARCH_SELECTED=${ARCH_FLAG}" | tee "${OUT_DIR}/arch_selected.txt"
cat "${OUT_DIR}/ptxas_tubeguard_top2_bench.txt"

nvcc -O3 -std=c++17 -arch="${ARCH_FLAG}" -Xptxas=-v \
    "${STAGE_DIR}/adaptive_mcfwht_nvfp4_bench.cu" -o "${OUT_DIR}/adaptive_mcfwht_nvfp4_bench" \
    > "${OUT_DIR}/ptxas_adaptive_mcfwht_nvfp4_bench.txt" 2>&1
cat "${OUT_DIR}/ptxas_adaptive_mcfwht_nvfp4_bench.txt"

# Study 3: siliquant brev_sm120_bench
echo "=== 2b. COMPILE STUDY 3 (siliquant brev_sm120_bench) ==="
python3 -I -B "${STAGE_DIR}/siliquant_bench/golden_cpu_ref.py" > "${SILIQ_OUT}/golden_cpu_ref.json"
cat "${SILIQ_OUT}/golden_cpu_ref.json"

NVML_LFLAGS="-lnvidia-ml"
if [ -d /usr/local/cuda/lib64/stubs ]; then
    NVML_LFLAGS="-L/usr/local/cuda/lib64/stubs -lnvidia-ml"
fi
if [ -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 ]; then
    NVML_LFLAGS="-L/usr/lib/x86_64-linux-gnu -l:libnvidia-ml.so.1"
fi
nvcc -arch="${ARCH_FLAG}" -O3 -lineinfo --ptxas-options=-v \
    "${STAGE_DIR}/siliquant_bench/nvfp4_mcfwht_sm120.cu" ${NVML_LFLAGS} \
    -o "${SILIQ_OUT}/nvfp4_mcfwht_sm120" \
    > "${SILIQ_OUT}/ptxas_report.txt" 2>&1
cat "${SILIQ_OUT}/ptxas_report.txt"

echo "=== 3. DUMP SASS VIA CUOBJDUMP ==="
cuobjdump --dump-sass "${OUT_DIR}/tubeguard_top2_bench" > "${OUT_DIR}/sass_tubeguard_top2_bench.txt"
cuobjdump --dump-sass "${OUT_DIR}/adaptive_mcfwht_nvfp4_bench" > "${OUT_DIR}/sass_adaptive_mcfwht_nvfp4_bench.txt"
cuobjdump --dump-sass "${SILIQ_OUT}/nvfp4_mcfwht_sm120" > "${SILIQ_OUT}/kernel.sass"

echo "=== 4. START 10 HZ NVML LOGGER & RUN ALL VERIFY + BENCHMARK SUITES ==="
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

echo "--- Study 1: TubeGuard Top-2 Bit-Exact Verification ---"
echo "tg_verify" > "${PHASE_FILE}"
"${OUT_DIR}/tubeguard_top2_bench" --mode verify --out "${OUT_DIR}/tubeguard_verify.json"

echo "--- Study 1: TubeGuard Top-2 36-Config Sweep + Sustained NVML ---"
"${OUT_DIR}/tubeguard_top2_bench" --mode bench --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/tubeguard_bench.json" \
    > "${OUT_DIR}/tubeguard_bench_stdout.txt"

echo "--- Study 2: Adaptive Crest-Gated MC-FWHT + NVFP4 Verification ---"
echo "ad_verify" > "${PHASE_FILE}"
"${OUT_DIR}/adaptive_mcfwht_nvfp4_bench" --mode verify --out "${OUT_DIR}/adaptive_verify.json"

echo "--- Study 2: Adaptive Crest-Gated Accuracy (5 Regimes x 5 Arms) ---"
"${OUT_DIR}/adaptive_mcfwht_nvfp4_bench" --mode accuracy --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/adaptive_accuracy.json" \
    > "${OUT_DIR}/adaptive_accuracy_stdout.txt"

echo "--- Study 2: Adaptive Crest-Gated Sustained Throughput + NVML (8192x4096) ---"
"${OUT_DIR}/adaptive_mcfwht_nvfp4_bench" --mode bench --phase-file "${PHASE_FILE}" --out "${OUT_DIR}/adaptive_bench.json" \
    > "${OUT_DIR}/adaptive_bench_stdout.txt"

echo "--- Study 3: Live siliquant brev_sm120_bench (W5 + 16384x4096 BW) ---"
echo "siliquant_bench" > "${PHASE_FILE}"
"${SILIQ_OUT}/nvfp4_mcfwht_sm120" | tee "${SILIQ_OUT}/sm120_bench_receipt.json"

sleep 0.5
echo "nvml_stop" > "${PHASE_FILE}"
kill -TERM "${NVML_PID}" 2>/dev/null || true
wait "${NVML_PID}" 2>/dev/null || true
trap - EXIT

echo "=== 5. ROOT NSIGHT COMPUTE (ncu) PROFILING ==="
NCU_BIN="$(which ncu 2>/dev/null || find /usr/local /opt/nvidia -name ncu -type f 2>/dev/null | head -n 1 || true)"
echo "NCU_BIN=${NCU_BIN}" | tee "${OUT_DIR}/ncu_status.txt"
if [ -n "${NCU_BIN}" ]; then
    NCU_METRICS="gpu__time_duration.sum,launch__registers_per_thread,launch__shared_mem_per_block_static,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,sm__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum,dram__bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed"
    set +e
    sudo "${NCU_BIN}" --csv --page raw --metrics "${NCU_METRICS}" \
        --kernel-name-base demangled \
        "${OUT_DIR}/tubeguard_top2_bench" --mode ncu \
        > "${OUT_DIR}/ncu_tubeguard_raw.csv" 2> "${OUT_DIR}/ncu_tubeguard_stderr.txt"
    RC_TG=$?

    sudo "${NCU_BIN}" --csv --page raw --metrics "${NCU_METRICS}" \
        --kernel-name-base demangled \
        "${OUT_DIR}/adaptive_mcfwht_nvfp4_bench" --mode ncu \
        > "${OUT_DIR}/ncu_adaptive_raw.csv" 2> "${OUT_DIR}/ncu_adaptive_stderr.txt"
    RC_AD=$?

    SQ_METRICS="smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,launch__registers_per_thread,launch__shared_mem_per_block_static,dram__throughput.avg.pct_of_peak_sustained_elapsed"
    rm -f "${SILIQ_OUT}/ncu_metrics.csv" "${SILIQ_OUT}/ncu_stderr.txt"
    RC_SQ=0
    for mode_idx in 0 1 2; do
        sudo "${NCU_BIN}" --csv --page raw \
            --metrics "${SQ_METRICS}" \
            --kernel-name-base mangled --kernel-name "regex:nvfp4_block16_quant_kernelILi${mode_idx}EE" \
            --launch-skip 20 --launch-count 1 \
            "${SILIQ_OUT}/nvfp4_mcfwht_sm120" \
            > "${SILIQ_OUT}/ncu_m${mode_idx}.csv" 2>> "${SILIQ_OUT}/ncu_stderr.txt"
        rc_m=$?
        if [ "${rc_m}" -ne 0 ]; then RC_SQ="${rc_m}"; fi
        if [ "${mode_idx}" -eq 0 ]; then
            cat "${SILIQ_OUT}/ncu_m0.csv" > "${SILIQ_OUT}/ncu_metrics.csv"
        else
            tail -n +3 "${SILIQ_OUT}/ncu_m${mode_idx}.csv" >> "${SILIQ_OUT}/ncu_metrics.csv"
        fi
        rm -f "${SILIQ_OUT}/ncu_m${mode_idx}.csv"
    done
    set -e
    echo "NCU_RC_TG=${RC_TG} NCU_RC_AD=${RC_AD} NCU_RC_SQ=${RC_SQ}" | tee -a "${OUT_DIR}/ncu_status.txt"
else
    echo "NCU_NOT_FOUND=1" | tee -a "${OUT_DIR}/ncu_status.txt"
fi

# Strip compiled ELF binaries before parsing & hashing
rm -f "${OUT_DIR}/tubeguard_top2_bench" \
      "${OUT_DIR}/adaptive_mcfwht_nvfp4_bench" \
      "${SILIQ_OUT}/nvfp4_mcfwht_sm120" \
      "${OUT_DIR}/tubeguard_bench_stdout.txt" \
      "${OUT_DIR}/adaptive_accuracy_stdout.txt" \
      "${OUT_DIR}/adaptive_bench_stdout.txt"

echo "=== 6. PARSE ALL ARTIFACTS & GENERATE SHA256SUMS ==="
python3 -I -B "${STAGE_DIR}/parse_telemetry.py" "${OUT_DIR}"
ls -lh "${OUT_DIR}" "${SILIQ_OUT}"
echo "REMOTE_RUN_COMPLETE=1"
