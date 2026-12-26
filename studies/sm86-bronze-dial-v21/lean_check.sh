#!/usr/bin/env bash
# Elaborate and kernel-recheck the Lean file (requires Lean >= 4.37.1 and leanchecker).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
N=BronzeDialQueueTheoremV21
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp "$N.lean" "$TMP/"
grep -nE '\b(sorry|admit|native_decide|axiom|unsafe|implemented_by|bv_decide)\b' "$N.lean" | grep -v '^[0-9]*:#print axioms' && { echo 'forbidden token'; exit 1; }
out=$(cd "$TMP" && lean -o "$N.olean" "$N.lean" && LEAN_PATH=. leanchecker --fresh "$N" </dev/null && lean --version 2>&1)
printf '%s\n' "$out" > lean_stdout.txt
if grep -nE 'warning|error|sorryAx' lean_stdout.txt; then echo 'FAIL warnings or sorry'; exit 1; fi
python3 -I -B - "$N.lean" lean_stdout.txt <<'P'
import re, sys
want = re.findall(r'^#print axioms (\S+)', open(sys.argv[1]).read(), re.M)
thms = re.findall(r'^theorem (\S+)', open(sys.argv[1]).read(), re.M)
out = open(sys.argv[2]).read()
dep = dict(re.findall(r"'(\S+)' depends on axioms:\s*\[([^\]]*)\]", out)) | {n: '' for n in re.findall(r"'(\S+)' does not depend on any axioms", out)}
ok = {'propext', 'Classical.choice', 'Quot.sound'}
bad = [n for n in want if n not in dep or not set(re.findall(r'[\w.]+', dep[n])) <= ok]
if bad or len(want) != len(thms):
    sys.exit(f'FAIL axioms {bad} {len(want)} {len(thms)}')
print(f'LEAN PASS: {len(want)}/{len(thms)} theorems, axioms within propext, Classical.choice, Quot.sound; 0 warnings, 0 sorry; leanchecker --fresh exit 0')
P
