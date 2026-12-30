#!/usr/bin/env bash
# Run in a NEW copy with no raw data, no LOCK and no derived results.
set -euo pipefail
cd "$(dirname "$0")"
py="$HOME/.venvs/research-gpu/bin/python3"
test ! -e LOCK.json && test ! -e raw/fit_all.run.json || exit 2
mkdir -p build raw weights .cache/tmp
export TMPDIR="$PWD/.cache/tmp"
sha256sum -c PREREGISTRATION.sha256
./compile.sh >build/compile.log 2>&1
./guard.sh fit_all
./guard.sh validate_all
"$py" -I -B -c 'import sys,runpy;sys.path.insert(0,".");runpy.run_path("lock.py",run_name="__main__")'
chmod 444 LOCK.*
"$py" -I -B mount_test.py
./guard.sh attention_all
./remaining.sh
"$py" -I -B rebuild.py
"$py" -I -B mutate_study.py --collect
"$py" -I -B run_r4.py --collect
"$py" -I -B seal.py
"$py" -I -B run_r4.py
sha256sum -c SHA256SUMS
