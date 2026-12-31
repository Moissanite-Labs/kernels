#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
python3 -I -B verify_householder_wy.py
python3 -I -O -B verify_householder_wy.py
python3 -I -B -W error verify_householder_wy.py
if [ -f SHA256SUMS ]; then
    shasum -a 256 -c SHA256SUMS
fi
