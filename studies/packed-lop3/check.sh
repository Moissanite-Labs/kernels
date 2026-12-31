#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
report=$(mktemp)
trap 'rm -f "$report"' EXIT
for flags in '-I -B' '-I -O -B' '-I -B -W error'; do
    python3 $flags verify_wht3_and_drought_router.py > "$report"
    cmp receipts/exact.json "$report"
    python3 $flags audit_router.py > "$report"
    cmp receipts/oracle.json "$report"
done
python3 -I -B score.py receipts
