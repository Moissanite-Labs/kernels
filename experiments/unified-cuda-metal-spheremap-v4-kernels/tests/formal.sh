#!/usr/bin/env bash
set -euo pipefail
# Run from the package root. The caller provides an empty build directory.
dest=${1:?supply a scratch directory}
cp -R lean "$dest/lean"
cd "$dest/lean"
[[ $(lean --version) == *"version 4.37.1,"* ]]
[[ $(grep '^import ' Certified.lean) == 'import Init' ]]
if grep -nE '\b(sorry|admit|axiom|unsafe|native_decide|implemented_by)\b' Certified.lean; then
    echo "Unexpected declaration" >&2
    exit 1
fi
lean --version
lake build --wfail
echo "lake build --wfail exit=0"
lake env "$HOME/.local/bin/leanchecker" --fresh -v Certified
echo "leanchecker --fresh -v Certified exit=0"
cp Certified.lean Report.lean
awk '/^theorem / {print "#print axioms Certified." $2}' Certified.lean >> Report.lean
lake env lean Report.lean > dependencies.txt
cat dependencies.txt
count=$(grep -c '^theorem ' Certified.lean)
[[ "$count" == 43 ]]
[[ $(grep -c "does not depend on any axioms" dependencies.txt) == "$count" ]]
echo "theorems=$count axiom_dependencies=0"
python3 - <<'PY'
from pathlib import Path
import subprocess

source = Path('Certified.lean').read_text()
mutations = [
    ('b * q.val + r.val', 'b * q.val + 0'),
    ('if x = y then ⟨0, by decide⟩', 'if x = y then ⟨1, by decide⟩'),
    ('(t + 1) % 2 ≠ t % 2', '(t + 2) % 2 ≠ t % 2'),
    ('hg : Nat.gcd a m = 1', 'hg : Nat.gcd a m = 2'),
]
for before, after in mutations:
    if before not in source:
        raise RuntimeError('mutation did not match')
    Path('Broken.lean').write_text(source.replace(before, after, 1))
    result = subprocess.run(['lean', 'Broken.lean'], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 1 or 'error:' not in result.stdout:
        raise RuntimeError('expected proof rejection')
print('proof_mutations_rejected=4')
PY
