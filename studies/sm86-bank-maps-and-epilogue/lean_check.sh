#!/usr/bin/env bash
# Elaborate and kernel-recheck Eim1BareChip.lean with Lean 4.37.1 and leanchecker --fresh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
N=Eim1BareChip
TMPDIR_LEAN=$(mktemp -d)
trap 'rm -rf "$TMPDIR_LEAN"' EXIT
cp "$N.lean" "$TMPDIR_LEAN/"
if grep -nE '\b(sorry|admit|native_decide|axiom|unsafe|implemented_by|bv_decide)\b' "$N.lean" | grep -v '^[0-9]*:#print axioms'; then
  echo 'forbidden token'
  exit 1
fi
out=$(cd "$TMPDIR_LEAN" && lean -o "$N.olean" "$N.lean" 2>&1 && LEAN_PATH=. leanchecker --fresh "$N" </dev/null 2>&1 && lean --version 2>&1)
printf '%s\n' "$out"
if grep -nE 'warning|error|sorryAx' <<<"$out"; then
  echo 'FAIL warnings or sorry'
  exit 1
fi
python3 -I -B - "$N.lean" <<<"$out" <<'P'
import re, sys
src, out = open(sys.argv[1]).read(), sys.stdin.read()
want = [n.rsplit('.', 1)[-1] for n in re.findall(r'^#print axioms (\S+)', src, re.M)]
thms = re.findall(r'^theorem (\S+)', src, re.M)
dep = {n.rsplit('.', 1)[-1]: a for n, a in re.findall(r"'(\S+)' depends on axioms:\s*\[([^\]]*)\]", out)}
dep |= {n.rsplit('.', 1)[-1]: '' for n in re.findall(r"'(\S+)' does not depend on any axioms", out)}
ok = {'propext', 'Classical.choice', 'Quot.sound'}
bad = [n for n in thms if n not in dep or not set(re.findall(r'[\w.]+', dep[n])) <= ok]
if bad or sorted(want) != sorted(thms):
    sys.exit(f'FAIL axioms {bad} {len(want)} {len(thms)}')
print(f'LEAN PASS: {len(thms)}/{len(thms)} theorems, standard axioms only, 0 warnings, 0 sorry, leanchecker --fresh exit 0')
P
