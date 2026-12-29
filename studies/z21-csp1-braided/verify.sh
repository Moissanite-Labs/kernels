#!/usr/bin/env bash
# Recompute receipts in temporary storage. Never dispatch device work.
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
unset TRITON_INTERPRET TRITON_DEFAULT_FP_FUSION TRITON_FORCE_DISABLE_FP_FUSION
py=${BENCH_PYTHON:-"python3"}
if [[ ! -x $py ]]; then py=$(command -v python3); fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export TRITON_CACHE_DIR="$tmp/cache"
case "${1:-}" in
  "") sha256sum -c PREREG_SHA256SUMS; sha256sum -c SHA256SUMS ;;
  --record) mkdir -p receipts ;;
  *) echo "Use ./verify.sh or ./verify.sh --record for a new CPU release" >&2; exit 2 ;;
esac
"$py" -I -B - <<'PY'
import ast
import pathlib
for path in sorted(pathlib.Path('.').glob('*.py')):
    if any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(path.read_text()))):
        raise ValueError(f"bare assert in {path}")
print("Python AST checks passed")
PY
function run_variant() {
  local mode=$1
  shift
  mkdir "$tmp/$mode"
  "$py" -I -B "$@" verify_exact.py > "$tmp/$mode/exact.json"
  "$py" -I -B "$@" run_cuda_bench.py --smoke > "$tmp/$mode/cpu_smoke.json"
  "$py" -I -B "$@" run_metal_bench.py --smoke > "$tmp/$mode/metal_smoke.json"
  TRITON_INTERPRET=1 "$py" -I -B "$@" triton_z21_block_gemm.py > "$tmp/$mode/interpreter.json"
  "$py" -I -B "$@" triton_z21_block_gemm.py --offline-sm86 > "$tmp/$mode/offline_sm86.json"
  "$py" -I -B "$@" roofline.py > "$tmp/$mode/roofline.json"
  echo "Completed $mode"
}
run_variant base
run_variant optimized -O
run_variant strict -W error
for file in "$tmp"/base/*.json; do
  name=${file##*/}
  cmp "$file" "$tmp/optimized/$name"
  cmp "$file" "$tmp/strict/$name"
  if [[ ${1:-} == --record ]]; then cp "$file" "receipts/$name"; fi
  cmp "$file" "receipts/$name"
  echo "$name byte-identical 3/3"
done
(
  cd "$tmp"
  sha256sum base/*.json optimized/*.json strict/*.json
) > "$tmp/verification.txt"
if [[ ${1:-} == --record ]]; then cp "$tmp/verification.txt" receipts/verification.txt; fi
cmp "$tmp/verification.txt" receipts/verification.txt
echo "PASS CPU verification passed"
