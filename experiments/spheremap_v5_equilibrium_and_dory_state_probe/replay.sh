#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
py="${PYTHON:-python3}"
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/{base,opt,warn}; rmdir "$tmp"' EXIT
"$py" -I -B verify_cpu.py > "$tmp/base"
"$py" -I -O -B verify_cpu.py > "$tmp/opt"
"$py" -I -B -W error verify_cpu.py > "$tmp/warn"
cmp "$tmp/base" "$tmp/opt"
cmp "$tmp/base" "$tmp/warn"
cat "$tmp/base"
