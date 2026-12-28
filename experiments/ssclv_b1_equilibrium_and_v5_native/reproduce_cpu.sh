#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c --quiet SHA256SUMS
tmp=$(mktemp -d)
trap 'unlink "$tmp/plain"; unlink "$tmp/optimized"; unlink "$tmp/warnings"; rmdir "$tmp"' EXIT
python3 -I -B src/replay.py > "$tmp/plain"
python3 -I -O -B src/replay.py > "$tmp/optimized"
python3 -I -B -W error src/replay.py > "$tmp/warnings"
cmp "$tmp/plain" "$tmp/optimized"
cmp "$tmp/plain" "$tmp/warnings"
cat "$tmp/plain"
