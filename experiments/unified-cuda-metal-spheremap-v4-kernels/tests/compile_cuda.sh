#!/usr/bin/env bash
# No linking, launch, runtime API calls or device discovery.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
out=${1:?supply a scratch directory}
export TMPDIR="$out"
nvcc --version
echo "compile only, CUDA_VISIBLE_DEVICES empty"
for arch in sm_86 sm_90; do
    flags=(-arch="$arch" -std=c++17 -O3 --ftz=false --fmad=false)
    echo "nvcc ${flags[*]} --cubin -Xptxas=-v src/cuda/kernels.cu"
    nvcc "${flags[@]}" --cubin -Xptxas=-v src/cuda/kernels.cu -o "$out/$arch.cubin" 2>&1 |
        sed -e '/Compile time/d'
    echo "cubin $arch exit=0"
    echo "nvcc ${flags[*]} -c src/cuda/bench.cu"
    nvcc "${flags[@]}" -c src/cuda/bench.cu -o "$out/$arch.o"
    echo "benchmark object $arch exit=0"
    if command -v cuobjdump >/dev/null; then
        cuobjdump --dump-sass "$out/$arch.cubin" > "$out/$arch.sass"
        python3 - "$out/$arch.sass" <<'PY'
from pathlib import Path
import sys

blocks = Path(sys.argv[1]).read_text().split("Function :")[1:]
for width in (3, 4):
    block, = [s for s in blocks if f"lutILj{width}E" in s.splitlines()[0]]
    stats = {op: block.count(op) for op in ("LDGSTS", "SHFL.IDX", "FFMA")}
    if min(stats.values()) == 0:
        raise RuntimeError("missing copy, shuffle or FMA instructions")
    print("LUT", width, "static instruction counts", stats)
PY
    fi
done
