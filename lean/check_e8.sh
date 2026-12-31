#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" LEAN_NUM_THREADS=1
mkdir -p ../build
exec flock -w 900 "${LEAN_POOL_LOCK:-/tmp/silikernels_lean_pool.lock}" bash -euo pipefail <<'CHECK'
# The repository's packet-LUT audit requires a source tree without lean/.lake.
project=$(mktemp -d ../build/e8-lean.XXXXXXXX)
trap 'rm -rf -- "$project"' EXIT
cp -R E8Gemv E8Gemv.lean E8Audit.lean lakefile.toml lake-manifest.json lean-toolchain "$project/"
project=$(realpath "$project")
cd "$project"
lean --version | cut -d, -f1 | tr -d '('
lake build E8Gemv > ../e8-lake.log 2>&1 || {
    tail -80 ../e8-lake.log
    exit 1
}
if grep -E 'warning:|depends on axioms:' ../e8-lake.log; then exit 1; fi
echo 'lake build E8Gemv RC=0'
export LEAN_PATH=".lake/build/lib/lean"
leanchecker --fresh E8Gemv > ../e8-replay.log 2>&1 || {
    tail -40 ../e8-replay.log
    exit 1
}
echo 'leanchecker --fresh E8Gemv RC=0'
lean -DwarningAsError=true --run E8Audit.lean
CHECK
