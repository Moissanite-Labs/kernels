#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
[[ "${ALLOW_DEVICE:-}" == 1 ]] || { echo 'Device benchmark needs ALLOW_DEVICE=1' >&2; exit 2; }
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo 'Run in a native arm64 shell on macOS' >&2; exit 2; }
cd "$(dirname "$0")"
work=$(mktemp -d "$PWD/../metal-run.XXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work" XDG_CACHE_HOME="$work/cache" CLANG_MODULE_CACHE_PATH="$work/modules"
export SWIFT_MODULECACHE_PATH="$work/swift-modules"
repeats=${REPEATS:-10}
xcrun -sdk macosx clang++ -O3 -std=c++17 -ffp-contract=off tests/fixtures.cpp -o "$work/fixtures"
"$work/fixtures" "$work/data"
python3 src/metal/bench_mlx.py "$work/data" --repeats "$repeats" --validate
xcrun -sdk macosx metal -std=metal3.2 -fno-fast-math -c src/metal/sphere.metal -o "$work/kernels.air"
xcrun -sdk macosx metallib "$work/kernels.air" -o "$work/kernels.metallib"
xcrun -sdk macosx swiftc -O -framework Metal src/metal/bench.swift -o "$work/bench"
"$work/bench" "$work/kernels.metallib" "$work/data" "$repeats"
python3 src/metal/bench_mlx.py "$work/data" --repeats "$repeats"
