#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:-results}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TMPDIR="$(realpath ..)/work" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p "$TMPDIR"
py="${PYTHON:-python3}"
gate="${APROS_GATE:-verify_apros_gate.py}"
sha256sum -c "$out/protocol.sha256"
bash tests.sh > "$out/tests.log" 2>&1
test "$(grep -cx OK "$out/tests.log")" -eq 3
"$py" -I -B overlap.py "$out" > "$out/overlap.json"
python3 -I -B audit.py "$out" > "${TMPDIR}/verify_audit.log"
function check_prose() {
    python3 -I -B report.py "$out" > "$out/scorecard.md"
    test "$(wc -l < "$out/scorecard.md")" -le 65
    report="$out/scorecard.md"
    python3 -I -B "$gate" --dupes --strict README.md "$report" | sed "s|$report|results/scorecard.md|g" | tee "$out/prose.log"
    grep -q '0 failure(s), 0 warning(s)' "$out/prose.log"
    if grep -q "$(printf '\342\200\224')" README.md "$report"; then exit 1; fi
}
function check_bundle() {
    test -z "$(find .. -type f \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name '*.pth' -o -name '*.gguf' \) -print -quit)"
    if [[ "$out" == results ]]; then
        find . -type f ! -path ./SHA256SUMS -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
        sha256sum -c SHA256SUMS > "${TMPDIR}/checksums.log"
    else
        (cd "$out"; find . -type f ! -path ./SHA256SUMS -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS; sha256sum -c SHA256SUMS > /dev/null)
    fi
}
if [[ -e "$out/release.json" ]]; then
    python3 -I -B inventory.py > "$out/inventory.json"
    "$py" -I -B confirm.py "$out" > "${TMPDIR}/release_checks.log" 2>&1
fi
check_prose
check_bundle
python3 -I -B - "$out/audit.json" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads(p.read_text())
a["K4"]=True
if a["disk_reload"]:
    scan=json.loads((p.parent / "inventory.json").read_text())
    a["K4"] = not (scan["experiment"] or scan["added"] or scan["removed"])
    if not a["K4"]:
        a["verdict"]="NO_RELEASE"
if all(a[k] for k in ("K1","K2","K3","K4")):
    a["verdict"]="PROMOTE"
p.write_text(json.dumps(a,indent=2,allow_nan=False)+"\n")
PY
check_prose
check_bundle
