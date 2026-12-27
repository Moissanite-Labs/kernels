#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v shasum >/dev/null 2>&1; then
  HASH_CMD=(shasum -a 256)
  shasum -a 256 -c SHA256SUMS
else
  HASH_CMD=(sha256sum)
  sha256sum -c SHA256SUMS
fi

out1=$(python3 -I -B verify_metal_ternary_bitslip_fwht512.py)
out2=$(python3 -I -O -B verify_metal_ternary_bitslip_fwht512.py)
out3=$(python3 -I -B -W error verify_metal_ternary_bitslip_fwht512.py)

h1=$(printf '%s\n' "$out1" | "${HASH_CMD[@]}" | awk '{print $1}')
h2=$(printf '%s\n' "$out2" | "${HASH_CMD[@]}" | awk '{print $1}')
h3=$(printf '%s\n' "$out3" | "${HASH_CMD[@]}" | awk '{print $1}')

if [ "$h1" != "$h2" ] || [ "$h1" != "$h3" ]; then
  echo "FAIL: 3-mode stdout hashes diverged: $h1 $h2 $h3" >&2
  exit 1
fi

printf '%s\n' "$out1"
python3 -I -B verify_metal_ternary_bitslip_fwht512.py --fault-test
echo "PASS: 3-mode -I parity + fault-test verified (stdout sha256: $h1)"
