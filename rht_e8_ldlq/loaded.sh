#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
py="${PYTHON:-python3}"
mkdir -p build
load_dir=$(mktemp -d "$PWD/build/load.XXXXXXXX")
export load_dir
# Exercise the actual two scoring paths, keeping their receipts out of results/.
# The workers exit after the current model when the last benchmark finishes.
exercise() {
    "$py" -I -B -c '
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import score
d=score.RESULTS=Path(os.environ["load_dir"])
def methods():
    while not (d/"done").exists():
        yield "e15zero_r64L"
        if not (d/"done").exists():
            yield "e12zero_r64D"
score.evaluate(methods(),bool(int(sys.argv[1])))' "$1"
}
trap 'touch "$load_dir/done"' EXIT
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 exercise 0 >"$load_dir/fp.log" &
fp=$!
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 exercise 1 >"$load_dir/a8.log" &
a8=$!
make engine-loaded grouped-engine-time wide-engine-time profile profile-full
touch "$load_dir/done"
wait "$fp"
wait "$a8"
