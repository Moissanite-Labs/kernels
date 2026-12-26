#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" HF_HOME=/nonexistent
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
if command -v sha256sum >/dev/null; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi
flags=(-std=c++17 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
"${CXX:-c++}" "${flags[@]}" test_gate.cpp -o "$scratch/test_gate"
"${CXX:-c++}" "${flags[@]}" replay.cpp -o "$scratch/replay"

verify_python() {
  python3 -I -B "$@" > "$scratch/a"
  python3 -I -O -B "$@" > "$scratch/b"
  python3 -I -B -W error "$@" > "$scratch/c"
  cmp "$scratch/a" "$scratch/b"
  cmp "$scratch/a" "$scratch/c"
  cat "$scratch/a"
}

verify_python verify_gate.py "$scratch/test_gate"
verify_python shared_fixture.py
verify_python receipts.py "$@"
"$scratch/replay"
if [[ "${HOLDOUT:-0}" == 1 ]]; then
  "$scratch/replay" --holdout
fi
echo "ALL_CHECKS_PASS=1"
