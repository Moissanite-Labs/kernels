#!/usr/bin/env bash
# R4 verification gate: 3-mode isolated Python (-I) byte-identical parity + SHA256SUMS check
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

TMP_A="$(mktemp)"
TMP_B="$(mktemp)"
TMP_C="$(mktemp)"
trap 'rm -f "$TMP_A" "$TMP_B" "$TMP_C"' EXIT

python3 -I -B verify_wdcsd_v5_hetero.py > "$TMP_A"
python3 -I -O -B verify_wdcsd_v5_hetero.py > "$TMP_B"
python3 -I -B -W error verify_wdcsd_v5_hetero.py > "$TMP_C"

diff -u "$TMP_A" "$TMP_B"
diff -u "$TMP_A" "$TMP_C"

if [[ -f SHA256SUMS ]]; then
    shasum -a 256 -c SHA256SUMS >/dev/null
    echo "[r4.sh] SHA256SUMS: OK" >&2
fi

echo "[r4.sh] 3-mode -I parity (-I -B, -I -O -B, -I -B -W error): BYTE-IDENTICAL PASS" >&2
cat "$TMP_A"
