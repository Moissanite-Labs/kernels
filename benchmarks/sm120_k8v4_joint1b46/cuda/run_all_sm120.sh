#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECEIPTS_DIR="${1:-${SCRIPT_DIR}/../receipts}"
mkdir -p "${RECEIPTS_DIR}"

# Robustly locate the highest-version CUDA toolkit across Ubuntu/AWS/Arch/container images
for d in $( (ls -d /usr/local/cuda/bin /usr/local/cuda/compute-sanitizer /usr/local/cuda-*/bin /usr/local/cuda-*/compute-sanitizer /opt/cuda/bin /opt/cuda/compute-sanitizer 2>/dev/null || true) | sort -V); do
  [ -d "${d}" ] && export PATH="${d}:${PATH}"
done
NVCC_BIN="$(command -v nvcc)"
CUDA_BIN_DIR="$(dirname "${NVCC_BIN}")"
export PATH="${CUDA_BIN_DIR}:${PATH}"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

ensure_cuda_tools() {
  local need_python=0
  local need_cuobjdump=0
  local need_nvdisasm=0
  local need_sanitizer=0
  command -v python3 >/dev/null 2>&1 || need_python=1
  command -v cuobjdump >/dev/null 2>&1 || need_cuobjdump=1
  command -v nvdisasm >/dev/null 2>&1 || need_nvdisasm=1
  command -v compute-sanitizer >/dev/null 2>&1 || need_sanitizer=1
  if [ "${need_cuobjdump}" -eq 1 ] || [ "${need_nvdisasm}" -eq 1 ] || [ "${need_sanitizer}" -eq 1 ]; then
    local found_c found_d found_s
    found_c="$(find /usr /opt -maxdepth 5 -type f -name cuobjdump 2>/dev/null | sort -V | tail -n 1 || true)"
    [ -n "${found_c}" ] && export PATH="$(dirname "${found_c}"):${PATH}" && need_cuobjdump=0
    found_d="$(find /usr /opt -maxdepth 5 -type f -name nvdisasm 2>/dev/null | sort -V | tail -n 1 || true)"
    [ -n "${found_d}" ] && export PATH="$(dirname "${found_d}"):${PATH}" && need_nvdisasm=0
    found_s="$(find /usr /opt -maxdepth 5 -type f -name compute-sanitizer 2>/dev/null | sort -V | tail -n 1 || true)"
    [ -n "${found_s}" ] && export PATH="$(dirname "${found_s}"):${PATH}" && need_sanitizer=0
  fi
  if { [ "${need_python}" -eq 1 ] || [ "${need_cuobjdump}" -eq 1 ] || [ "${need_nvdisasm}" -eq 1 ] || [ "${need_sanitizer}" -eq 1 ]; } && command -v apt-get >/dev/null 2>&1; then
    local cuda_mm
    cuda_mm="$("${NVCC_BIN}" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1-\2/p' | head -n 1)"
    echo "[setup] Installing missing tools (python3=${need_python}, cuobjdump=${need_cuobjdump}, nvdisasm=${need_nvdisasm}, sanitizer=${need_sanitizer}, cuda=${cuda_mm})..."
    ${SUDO} apt-get update -qq || true
    if [ "${need_python}" -eq 1 ]; then
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3 || true
    fi
    if [ "${need_cuobjdump}" -eq 1 ]; then
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "cuda-cuobjdump-${cuda_mm}" || \
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "cuda-command-line-tools-${cuda_mm}" || \
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-cuda-toolkit || true
    fi
    if [ "${need_nvdisasm}" -eq 1 ]; then
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "cuda-nvdisasm-${cuda_mm}" || \
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "cuda-command-line-tools-${cuda_mm}" || \
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-cuda-toolkit || true
    fi
    if [ "${need_sanitizer}" -eq 1 ]; then
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "cuda-sanitizer-${cuda_mm}" || \
      ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "cuda-command-line-tools-${cuda_mm}" || true
    fi
    for d in $( (ls -d /usr/local/cuda/bin /usr/local/cuda/compute-sanitizer /usr/local/cuda-*/bin /usr/local/cuda-*/compute-sanitizer 2>/dev/null || true) | sort -V); do
      [ -d "${d}" ] && export PATH="${d}:${PATH}"
    done
    export PATH="${CUDA_BIN_DIR}:${PATH}"
  fi
  command -v python3 >/dev/null 2>&1 || { echo "FATAL: python3 not found"; exit 127; }
  command -v cuobjdump >/dev/null 2>&1 || { echo "FATAL: cuobjdump not found"; exit 127; }
  command -v nvdisasm >/dev/null 2>&1 || { echo "FATAL: nvdisasm not found"; exit 127; }
  command -v compute-sanitizer >/dev/null 2>&1 || { echo "FATAL: compute-sanitizer not found"; exit 127; }
  export NVDISASM_PATH="$(command -v nvdisasm)"
  echo "[setup] python3=$(command -v python3) nvcc=$(command -v nvcc) cuobjdump=$(command -v cuobjdump) nvdisasm=${NVDISASM_PATH} compute-sanitizer=$(command -v compute-sanitizer)"
}
ensure_cuda_tools

BIN="/var/tmp/k8v4_joint1b46_bench"
PHASE_FILE="/var/tmp/k8v4_phase.txt"
SASS_TMP="/var/tmp/k8v4_full_sass.txt"
trap 'rm -f "${BIN}" "${PHASE_FILE}" "${SASS_TMP}"' EXIT

echo "=== [1/7] Hardware & Toolchain Fingerprint ==="
{
  echo "utc_timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "kernel=$(uname -srm)"
  echo "nvcc_version:"
  nvcc --version | tail -n 3
  echo "gpu_query:"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem --format=csv
} > "${RECEIPTS_DIR}/gpu_env.txt"
cat "${RECEIPTS_DIR}/gpu_env.txt"

echo "=== [2/7] Compile sm_120a (Zero --use_fast_math, ptxas -v audit) ==="
nvcc -O3 -std=c++17 \
  -gencode arch=compute_120a,code=sm_120a \
  -lineinfo -Xptxas=-v -Xcompiler -ffp-contract=off \
  "${SCRIPT_DIR}/k8v4_joint1b46_bench.cu" \
  -o "${BIN}" -lcublas -lcublasLt \
  2>&1 | sed -E 's|/[h]ome/[^/ ]+/|<HOME>/|g; s|/root/|<ROOT>/|g' \
  | tee "${RECEIPTS_DIR}/ptxas_build.log"

echo "=== [3/7] SASS Hardware Opcode & Zero-Spill Extraction ==="
cuobjdump --dump-sass "${BIN}" > "${SASS_TMP}"
python3 -I -B - "${SASS_TMP}" "${RECEIPTS_DIR}/sass_summary.json" "${RECEIPTS_DIR}/sass_witnesses.txt" << 'PY'
import json, re, sys
from pathlib import Path

sass_txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
blocks = re.split(r"\n\s*Function : ", sass_txt)[1:]

kernels = []
witness_lines = []
for blk in blocks:
    lines = blk.splitlines()
    name = lines[0].strip()
    f2fp = len(re.findall(r"\bF2FP\b", blk))
    hmma = len(re.findall(r"\bHMMA\.", blk))
    ex2 = len(re.findall(r"MUFU\.EX2", blk))
    shfl = len(re.findall(r"\bSHFL\.", blk))
    stl = len(re.findall(r"\bSTL\b", blk))
    ldl = len(re.findall(r"\bLDL\b", blk))
    kernels.append({
        "symbol": name,
        "f2fp_count": f2fp,
        "hmma_count": hmma,
        "mufu_ex2_count": ex2,
        "shfl_count": shfl,
        "stl_count": stl,
        "ldl_count": ldl,
    })
    if any(tag in name for tag in ("k_flashdecode_splitILi1ELi3", "k_flashdecode_combineILb1", "k_gemv_simt_joint1b46_b1", "k_gemm_tc_joint1b46")):
        witness_lines.append(f"=== {name} ===")
        hits = [ln.strip() for ln in lines if re.search(r"\b(F2FP|HMMA\.|MUFU\.EX2|SHFL\.)\b", ln)]
        witness_lines.extend(hits[:24])
        witness_lines.append("")

summary = {
    "arch": "sm_120a",
    "kernel_count": len(kernels),
    "total_f2fp": sum(k["f2fp_count"] for k in kernels),
    "total_hmma": sum(k["hmma_count"] for k in kernels),
    "total_stl": sum(k["stl_count"] for k in kernels),
    "total_ldl": sum(k["ldl_count"] for k in kernels),
    "flashdecode_k8v4_fwht_f2fp": sum(k["f2fp_count"] for k in kernels if "k_flashdecode_splitILi1ELi3ELb1" in k["symbol"]),
    "joint1b_tc_hmma": sum(k["hmma_count"] for k in kernels if "k_gemm_tc_joint1b46" in k["symbol"]),
    "joint1b_simt_f2fp": sum(k["f2fp_count"] for k in kernels if "k_gemv_simt_joint1b46_b1" in k["symbol"]),
    "kernels": kernels,
}
Path(sys.argv[2]).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
Path(sys.argv[3]).write_text("\n".join(witness_lines) + "\n", encoding="utf-8")
print(f"[SASS] kernels={summary['kernel_count']} F2FP={summary['total_f2fp']} HMMA={summary['total_hmma']} STL={summary['total_stl']} LDL={summary['total_ldl']}")
PY

echo "=== [4/7] compute-sanitizer 3/3 (memcheck, racecheck, initcheck) ==="
for tool in memcheck racecheck initcheck; do
  echo "  -> running compute-sanitizer --tool ${tool}"
  compute-sanitizer --tool "${tool}" --error-exitcode 1 \
    "${BIN}" --mode sanitizer_smoke \
    2>&1 | sed -E 's|/[h]ome/[^/ ]+/|<HOME>/|g; s|/root/|<ROOT>/|g' \
    | tee "${RECEIPTS_DIR}/sanitizer_${tool}.log"
done

echo "=== [5/7] Exact FP64 Oracle & Hardware Codec Verification ==="
"${BIN}" --mode verify --out-json "${RECEIPTS_DIR}/verify_raw.json"

echo "=== [6/7] Softmax-Key Wilkinson-Tube Causal Quality Suite ==="
"${BIN}" --mode quality --out-json "${RECEIPTS_DIR}/quality_raw.json"

echo "=== [7/7] Live Blackwell Cold-DRAM-Ring Benchmark + 10 Hz NVML ==="
echo "IDLE" > "${PHASE_FILE}"
python3 -I -B "${SCRIPT_DIR}/nvml_power_logger.py" \
  --csv "${RECEIPTS_DIR}/nvml_power_10hz.csv" \
  --summary "${RECEIPTS_DIR}/nvml_summary.json" \
  --phase-file "${PHASE_FILE}" \
  --hz 10.0 &
NVML_PID=$!
sleep 0.4

BENCH_RC=0
"${BIN}" --mode bench \
  --out-json "${RECEIPTS_DIR}/bench_raw.json" \
  --phase-file "${PHASE_FILE}" \
  --min-ms-attn 400 \
  --min-ms-layer 1200 || BENCH_RC=$?

sleep 0.3
kill -TERM "${NVML_PID}" 2>/dev/null || true
wait "${NVML_PID}" || true

if [ "${BENCH_RC}" -ne 0 ]; then
  echo "Benchmark failed with rc=${BENCH_RC}"
  exit "${BENCH_RC}"
fi

python3 -I -B "${SCRIPT_DIR}/parse_telemetry.py" --receipts-dir "${RECEIPTS_DIR}"
echo "=== ALL BLACKWELL SM_120A RUNS COMPLETED CLEANLY ==="
