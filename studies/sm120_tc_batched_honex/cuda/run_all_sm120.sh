#!/usr/bin/env bash
set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${STAGE_DIR}/out}"
MIN_MS="${MIN_MS:-600}"
mkdir -p "${OUT_DIR}"

for p in /opt/nvidia/nsight-compute/* /usr/local/cuda/bin /usr/local/cuda-13.2/bin; do
    if [ -d "$p" ]; then
        export PATH="$p:$PATH"
    fi
done

echo "=== 1. HARDWARE & TOOLCHAIN INVENTORY ==="
{
    echo "DATE_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "UNAME=$(uname -s) <redacted-host> $(uname -r) $(uname -m) $(uname -o)"
    echo "--- nvidia-smi ---"
    nvidia-smi
    echo "--- nvidia-smi csv ---"
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max --format=csv
    echo "--- nvcc ---"
    nvcc --version
    echo "--- cuobjdump ---"
    cuobjdump --version
    echo "--- compute-sanitizer ---"
    compute-sanitizer --version || true
    echo "--- gcc ---"
    gcc --version | head -n 2
    echo "--- cuda headers ---"
    ls -la /usr/local/cuda/include/cuda_fp4.h /usr/local/cuda/include/cuda_fp8.h /usr/local/cuda/include/cublasLt.h 2>&1 || true
} > "${OUT_DIR}/gpu_env.txt" 2>&1

head -n 35 "${OUT_DIR}/gpu_env.txt"

CC_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
CC_NUM="${CC_RAW/./}"
ARCH_FLAG="sm_${CC_NUM}a"

echo "=== 2. COMPILE ISO C11 HONE-X 24B ORACLE & SM_120A CUDA SUITE (${ARCH_FLAG}) ==="
cd "${STAGE_DIR}"
gcc -std=c11 -O3 -Wall -Wextra -Werror -c honex_24b_oracle.c -o "${OUT_DIR}/honex_24b_oracle.o"

# Strictly NO --use_fast_math so IEEE-754 isfinite/NaN fail-closed semantics are preserved.
nvcc -O3 -std=c++17 -gencode arch=compute_${CC_NUM}a,code=${ARCH_FLAG} -lineinfo -Xptxas=-v -Xcompiler -ffp-contract=off \
    tc_batched_honex_bench.cu "${OUT_DIR}/honex_24b_oracle.o" \
    -o "${OUT_DIR}/tc_batched_honex_bench" \
    -lcublas -lcublasLt \
    > "${OUT_DIR}/ptxas_build.log" 2>&1

echo "ARCH_SELECTED=${ARCH_FLAG}"
cat "${OUT_DIR}/ptxas_build.log"

echo "=== 3. DUMP SASS VIA CUOBJDUMP ==="
cuobjdump --dump-sass "${OUT_DIR}/tc_batched_honex_bench" > "${OUT_DIR}/sass_dump.txt"
echo "SASS_LINES=$(wc -l < "${OUT_DIR}/sass_dump.txt")"

echo "=== 4. COMPUTE-SANITIZER MEMCHECK ==="
{
    echo "--- memcheck 1: 4096x4096 B=16 arm=all ---"
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "${OUT_DIR}/tc_batched_honex_bench" --mode single --N 4096 --K 4096 --B 16 --arm all
    echo "--- memcheck 2: 151936x4096 B=32 arm=fused_lmhead_honex ---"
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "${OUT_DIR}/tc_batched_honex_bench" --mode single --N 151936 --K 4096 --B 32 --arm fused_lmhead_honex
    echo "--- memcheck 3: 151936x4096 B=1 arm=fused_lmhead_honex ---"
    compute-sanitizer --tool memcheck --error-exitcode 1 \
        "${OUT_DIR}/tc_batched_honex_bench" --mode single --N 151936 --K 4096 --B 1 --arm fused_lmhead_honex
} > "${OUT_DIR}/memcheck.log" 2>&1
grep -E "ERROR SUMMARY|\[SINGLE\]" "${OUT_DIR}/memcheck.log"

echo "=== 5. NUMERICAL VERIFY & BIT-EXACT HONE-X 24B STREAMING PARITY ==="
"${OUT_DIR}/tc_batched_honex_bench" --mode verify --out-json "${OUT_DIR}/verify_raw.json"
"${OUT_DIR}/tc_batched_honex_bench" --mode honex_parity --out-json "${OUT_DIR}/honex_stream_parity.json"

echo "=== 6. 10 HZ NVML LOGGER + SUSTAINED COLD-RING 5-ARM BENCHMARK ==="
PHASE_FILE="${OUT_DIR}/phase.txt"
echo "IDLE" > "${PHASE_FILE}"
python3 -I -B "${STAGE_DIR}/nvml_power_logger.py" \
    --csv "${OUT_DIR}/nvml_power_10hz.csv" \
    --summary "${OUT_DIR}/nvml_summary.json" \
    --phase-file "${PHASE_FILE}" \
    --hz 10.0 &
NVML_PID=$!
trap 'kill -TERM "${NVML_PID}" 2>/dev/null || true' EXIT

sleep 1.0
"${OUT_DIR}/tc_batched_honex_bench" \
    --mode bench \
    --min-ms "${MIN_MS}" \
    --phase-file "${PHASE_FILE}" \
    --out-json "${OUT_DIR}/bench_raw.json"

sleep 0.5
echo "IDLE" > "${PHASE_FILE}"
kill -TERM "${NVML_PID}" 2>/dev/null || true
wait "${NVML_PID}" 2>/dev/null || true
trap - EXIT

# Remove compiled binaries and temporary phase file before hashing receipts
rm -f "${OUT_DIR}/tc_batched_honex_bench" \
      "${OUT_DIR}/honex_24b_oracle.o" \
      "${OUT_DIR}/phase.txt"

echo "=== 7. PARSE TELEMETRY & EMIT SHA256SUMS ==="
python3 -I -B "${STAGE_DIR}/parse_telemetry.py" --receipts-dir "${OUT_DIR}"
ls -lh "${OUT_DIR}"
echo "REMOTE_RUN_COMPLETE=1"
