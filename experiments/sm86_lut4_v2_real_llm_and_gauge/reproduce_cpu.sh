#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -I -B src/replay.py
python3 -I -O -B src/replay.py >/dev/null
python3 -I -B -W error src/replay.py >/dev/null
sha256sum -c SHA256SUMS
