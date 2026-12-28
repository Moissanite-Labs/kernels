#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
sha256sum -c --quiet SHA256SUMS
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

reproduce() {
    local mode=$1
    shift
    python3 "$@" src/verify.py >&2
    python3 "$@" src/replay.py > "$tmp/$mode.json"
    cmp "$tmp/$mode.json" results/summary.json
    python3 "$@" src/plot.py "$tmp/$mode.json" > "$tmp/$mode.svg"
    cmp "$tmp/$mode.svg" results/pareto.svg
    python3 "$@" src/report.py "$tmp/$mode.json" > "$tmp/$mode.md"
    cmp "$tmp/$mode.md" RESULTS.md
    printf '%s  ' "$mode" >&2
    sha256sum < "$tmp/$mode.json" >&2
}

reproduce plain -I -B
reproduce optimized -I -O -B
reproduce warnings -I -B -W error
cat "$tmp/plain.json"
