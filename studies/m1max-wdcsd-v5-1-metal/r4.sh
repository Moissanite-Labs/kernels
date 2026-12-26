#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 -c SHA256SUMS
else
  sha256sum -c SHA256SUMS
fi

h1=$(python3 -I -B verify_wdcsd_v5_1_metal.py | tee /tmp/v51_r4_m1.json | shasum -a 256 | awk '{print $1}')
h2=$(python3 -I -O -B verify_wdcsd_v5_1_metal.py | tee /tmp/v51_r4_m2.json | shasum -a 256 | awk '{print $1}')
h3=$(python3 -I -B -W error verify_wdcsd_v5_1_metal.py | tee /tmp/v51_r4_m3.json | shasum -a 256 | awk '{print $1}')

rm -f /tmp/v51_r4_m1.json /tmp/v51_r4_m2.json /tmp/v51_r4_m3.json

if [ "$h1" != "$h2" ] || [ "$h1" != "$h3" ]; then
  echo "FAIL: 3-mode stdout hashes diverged: $h1 $h2 $h3" >&2
  exit 1
fi

echo "PASS: 3-mode -I parity verified (stdout sha256: $h1)"
