#!/usr/bin/env bash
# Run in a new output directory. Preserve the sealed evidence.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
base="$HOME/.cache/aletheia-snaps/gpu_wdcsd_v51"
guard="$HOME/Projects/expedition/scripts/host_resource_guard.py"
py="$HOME/.venvs/aletheia-gpu/bin/python3"
test -x "$py" && test -f "$guard" || exit 1
mkdir -p "$(dirname "$base")"
mkdir -m 700 "$base"
trap 'rm -rf -- "$base"' EXIT
export TMPDIR="$base" CUDA_CACHE_PATH="$base/cache"
out=$(mktemp -d "$root/../wd-csd-run.XXXXXXXX")
cp -R bench lean cuda "$out/"
mkdir "$out/results"
cd "$out"
CUDA_VISIBLE_DEVICES="" python3 -I -B "$guard" --exec --pool lean --min-mem-gib 12 \
  --require-gpu-idle --timeout-seconds 900 -- ./lean/check.sh | tee results/lean.txt
test -z "$(find "$base" "$out" -name .lake -print -quit)"
guarded() {
    python3 -I -B "$guard" --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 900 -- "$@"
}
guarded ./bench/build.sh
uv pip install --no-deps --target "$base/meter" --python "$py" nvidia-ml-py==13.620.70
guarded "$py" -I -B bench/run_rtx3080_bench.py
guarded "$py" -I -B bench/capture_extrema.py
cp "$base"/raw/* results/
export CUDA_VISIBLE_DEVICES=""
"$py" -I -B bench/verify_exact_oracle.py --write
"$py" -I -B bench/replay_analysis.py --write
./bench/check.sh
find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
echo "$out"
reading=$(timeout 10 nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
echo "$reading"
[[ $reading =~ ^([0-9]+),[[:space:]]*0$ && ${BASH_REMATCH[1]} -lt 50 ]]
