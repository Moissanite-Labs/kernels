#!/usr/bin/env bash
# Run in a clean sibling directory containing only study sources and the brief.
set -euo pipefail
cd "$(dirname "$0")"
test ! -f TEST_OPEN.json && test ! -e raw || { echo "Use a fresh directory" >&2; exit 1; }
mkdir -p raw build snapshots
py="python3"
"$py" -I -B register.py
chmod a-w PREREGISTRATION.json PREREGISTRATION.sha256
(cd ../prior_precast_pareto_64k; grep -E '  inputs/(train|validation|[ACJr])' SHA256SUMS | sha256sum --check --strict -)
(cd ../prior_priority_eviction_128k; grep -E '  [^/]+\.(py|cu|sh)$' SHA256SUMS | sha256sum --check --strict -)
./compile.sh > build/compile.log 2>&1
./guard.sh validate_all
"$py" -I -B lock.py
"$py" -I -B open_test.py
./compiler_reference.sh
./instrument.sh
./guard.sh ladder_all
./remaining.sh
./publish.sh
