#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
sha256sum -c SHA256SUMS
report=$(mktemp)
trap 'rm -f "$report"' EXIT
for flags in '-I -B' '-I -O -B' '-I -B -W error'; do
    python3 $flags verify.py > "$report"
    cmp receipts/exact.json "$report"
    python3 $flags score.py > "$report"
    cmp receipts/times.txt "$report"
done
cat receipts/exact.json "$report"
