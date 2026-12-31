#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES=""
make pose_generated.inc
tmp=$(mktemp -d)
cleanup() {
    for output in libcheck.so; do
        if [[ -f "$tmp/$output" ]]; then unlink "$tmp/$output"; fi
    done
    rmdir "$tmp"
}
trap cleanup EXIT
gcc -O3 -std=c11 -march=native -Wall -Wextra -Werror -Wpedantic -fPIC \
    -fsanitize=undefined -fno-sanitize-recover=all -shared \
    poseidon.c poly.c round.c -o "$tmp/libcheck.so"
python3 -I -B -W error - "$tmp/libcheck.so" <<'PY'
from contextlib import redirect_stdout
import ctypes
from io import StringIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import verify_exact as v

lib = ctypes.CDLL(sys.argv[1])
buf = StringIO()
with redirect_stdout(buf):
    v.pose_tests(lib)
    v.poly_check.verify(lib)
    v.round_check.verify(lib)
release = Path("R4.txt").read_text()
if buf.getvalue() not in release:
    raise RuntimeError("UBSan and release arithmetic receipts differ")
print("UBSan PASS on full differential suite and rounding sweep")
PY
