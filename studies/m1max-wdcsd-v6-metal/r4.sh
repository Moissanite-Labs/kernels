#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v shasum >/dev/null 2>&1; then
  SHA_CMD=(shasum -a 256)
else
  SHA_CMD=(sha256sum)
fi

"${SHA_CMD[@]}" -c SHA256SUMS

h1=$(python3 -I -B verify_wdcsd_v6_metal.py | "${SHA_CMD[@]}" | awk '{print $1}')
h2=$(python3 -I -O -B verify_wdcsd_v6_metal.py | "${SHA_CMD[@]}" | awk '{print $1}')
h3=$(python3 -I -B -W error verify_wdcsd_v6_metal.py | "${SHA_CMD[@]}" | awk '{print $1}')

if [ "$h1" != "$h2" ] || [ "$h1" != "$h3" ]; then
  echo "FAIL: 3-mode stdout hashes diverged: $h1 $h2 $h3" >&2
  exit 1
fi

echo "PASS: 3-mode -I parity verified (stdout sha256: $h1)"
