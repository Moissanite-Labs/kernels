#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" LEAN_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
base="$HOME/.cache/aletheia-snaps/gpu_wdcsd_v51"
mkdir -p "$base"
work=$(mktemp -d "$base/lean_test.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
cp Gather.lean lean-toolchain lakefile.toml "$work/"
cd "$work"
idle() {
  local reading
  reading=$(timeout 10 nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  [[ $reading =~ ^([0-9]+),[[:space:]]*0$ && ${BASH_REMATCH[1]} -lt 50 ]]
}
idle
if grep -nwE 'sorry|admit|axiom|native_decide|unsafe|extern|implemented_by|skipKernelTC|partial|opaque|Mathlib' Gather.lean; then exit 1; fi
test "$(grep '^import ' Gather.lean)" = 'import Init'
lake env lean --version >version
grep 'version 4\.37\.1,' version
lake build --wfail >build.log 2>&1 || { cat build.log; exit 1; }
if grep -Ei 'warning|error|sorryAx' build.log; then exit 1; fi
echo 'lake build --wfail passed, 0 warnings'
lake env "$HOME/.local/bin/leanchecker" --fresh Gather </dev/null
echo 'leanchecker --fresh Gather passed'
{ echo 'import Gather'; echo 'set_option format.width 10000'
  awk '$1 == "theorem" {print "#print axioms Gather."$2}' Gather.lean
} >Audit.lean
lake env lean Audit.lean >axioms.txt || { cat axioms.txt; exit 1; }
python3 -I -B - <<'PY'
from pathlib import Path
import re
names = re.findall(r"^theorem (\w+)", Path("Gather.lean").read_text(), re.M)
lines = Path("axioms.txt").read_text().splitlines()
if not names or len(set(names)) != len(names) or len(lines) != len(names):
    raise ValueError((names, lines))
free = 0
for n, line in zip(names, lines):
    match = re.fullmatch(r"'Gather\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^]]+)\])", line)
    if not match or match[1] != n or (match[2] and set(match[2].split(", ")) - {"propext","Classical.choice","Quot.sound"}):
        raise ValueError((n, line))
    free += match[2] is None
    print(line)
print(f"{len(names)} theorems, {free} axiom-free, {len(names)-free} using only standard axioms")
PY
idle
