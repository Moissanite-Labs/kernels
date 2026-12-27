#!/bin/sh
set -eu
cd "$(dirname "$0")"

echo "[1/6] Checking pre-Python symlink ban and bidirectional SHA256SUMS manifest completeness..."
if [ -L lean/.lake ]; then
    echo "FAIL: lean/.lake is a symlink" >&2
    exit 1
fi
if [ -n "$(find . -path './lean/.lake' -type d -prune -o -type l -print)" ]; then
    echo "FAIL: symlink present in study directory" >&2
    exit 1
fi
if grep -nvE '^[0-9a-f]{64}  [A-Za-z0-9_./-]+$' SHA256SUMS; then
    echo "FAIL: malformed SHA256SUMS line" >&2
    exit 1
fi
if grep -nE '(^|/)\.\.(/|$)|  (.*/)?SHA256SUMS$|  (\.git/|.*/\.git/)' SHA256SUMS; then
    echo "FAIL: forbidden path in SHA256SUMS" >&2
    exit 1
fi
MANIFEST_COUNT="$(wc -l < SHA256SUMS | tr -d ' ')"
if [ "$MANIFEST_COUNT" != "37" ]; then
    echo "FAIL: SHA256SUMS line count $MANIFEST_COUNT != 37" >&2
    exit 1
fi
TMP_FOUND="$(mktemp)"
TMP_LISTED="$(mktemp)"
trap 'rm -f "$TMP_FOUND" "$TMP_LISTED"' EXIT
find . -path './lean/.lake' -type d -prune -o ! -type d ! -path './SHA256SUMS' -print \
    | sed 's|^\./||' | LC_ALL=C sort > "$TMP_FOUND"
awk '{print $2}' SHA256SUMS | LC_ALL=C sort > "$TMP_LISTED"
if ! diff -u "$TMP_LISTED" "$TMP_FOUND"; then
    echo "FAIL: SHA256SUMS file inventory mismatch (missing or unlisted file)" >&2
    exit 1
fi
shasum -a 256 --strict -c SHA256SUMS >/dev/null
TREE_SHA="$(grep -E '  (lean|vendor)/' SHA256SUMS | LC_ALL=C sort -k2 | shasum -a 256 | awk '{print $1}')"
if [ "$TREE_SHA" != "197ecb0ea9c310b8f3b8a4fa875fb69ff2feafc0b9134d3d1ba56762140525a6" ]; then
    echo "FAIL: lean/ or vendor/ tree digest drift: $TREE_SHA" >&2
    exit 1
fi
echo "Manifest PASS ($(wc -l < SHA256SUMS | tr -d ' ') files exact bidirectional SHA-256 match + Stage-1 lean/vendor tree pin)"

echo "[2/6] Running packaging, hygiene, and string-aware Lean token checks..."
if [ -n "$(find . -path './lean/.lake' -type d -prune -o -name "__pycache__" -print)" ]; then
    echo "FAIL: __pycache__ directory present" >&2
    exit 1
fi
python3 -I -B - <<'PY'
import re
from pathlib import Path

bad_crlf, bad_host, bad_bin, bad_lean = [], [], [], []
needles = (b"/" + b"Users/", b"C:\\" + b"Users\\")
for p in sorted(Path(".").rglob("*")):
    if ".lake" in p.parts or not p.is_file():
        continue
    raw = p.read_bytes()
    if b"\r" in raw or "\u2028".encode("utf-8") in raw or "\u2029".encode("utf-8") in raw:
        bad_crlf.append(str(p))
    if any(n in raw for n in needles):
        bad_host.append(str(p))
    if b"\x00" in raw:
        bad_bin.append(str(p))

# String-, raw-string-, char-literal-, and comment-aware scanner across ALL lean/**/*.lean files
def strip_lean_comments_and_strings(src: str) -> str:
    out = []
    i, n = 0, len(src)
    depth = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        prev = src[i - 1] if i > 0 else ""
        prev_is_ident = prev.isalnum() or prev in ("_", "'")
        # Lean raw string literal: r"...", r#"..."#, r##"..."##, etc.
        if ch == "r" and not prev_is_ident:
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (i + 1)
                end_tok = '"' + ("#" * hashes)
                k = src.find(end_tok, j + 1)
                if k == -1:
                    out.append(" ")
                    break
                for c in src[i : k + len(end_tok)]:
                    if c == "\n":
                        out.append("\n")
                out.append(" ")
                i = k + len(end_tok)
                continue
        # Lean character literal: 'a', '\"', '\\', '\n', '\x41', '\u0041'
        if ch == "'" and not prev_is_ident:
            if i + 1 < n and src[i + 1] == "\\":
                j = i + 2
                if j < n and src[j] == "x":
                    j += 3
                elif j < n and src[j] == "u":
                    j += 5
                elif j < n:
                    j += 1
                if j < n and src[j] == "'":
                    out.append(" ")
                    i = j + 1
                    continue
            elif i + 2 < n and src[i + 1] != "\n" and src[i + 2] == "'":
                out.append(" ")
                i += 3
                continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            out.append(" ")
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "-":
            depth = 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)

banned_all_re = re.compile(
    r"\b(sorry|sorryAx|admit|axiom|native_decide|Float|unsafe|implemented_by|extern|partial|opaque|macro_rules|elab_rules|addDecl)\b"
)
banned_proof_re = re.compile(r"\b(macro|syntax|elab|Classical\.choice)\b|#eval\b|^\s*import\s+Lean\b", re.MULTILINE)
allowed_set_options = {
    "AffineLattice.lean": {"set_option linter.unusedSimpArgs false"},
    "CheckSignatures.lean": {"set_option linter.unusedVariables false"},
}
tc = Path("lean/lean-toolchain").read_text(encoding="utf-8").strip()
if tc != "leanprover/lean4:v4.36.0":
    raise SystemExit(f"FAIL: unexpected lean-toolchain: {tc}")
for lp in sorted(Path("lean").rglob("*.lean")):
    if ".lake" in lp.parts:
        continue
    text = lp.read_text(encoding="utf-8")
    stripped = strip_lean_comments_and_strings(text)
    if banned_all_re.search(stripped):
        bad_lean.append(str(lp))
        continue
    if lp.name != "CheckSignatures.lean" and banned_proof_re.search(stripped):
        bad_lean.append(str(lp))
        continue
    for ln in stripped.splitlines():
        if re.search(r"\bset_option\b", ln):
            if ln.strip() not in allowed_set_options.get(lp.name, set()):
                bad_lean.append(f"{lp} (set_option)")
                break

if bad_crlf:
    raise SystemExit("FAIL: CRLF/LS/PS bytes in " + ", ".join(bad_crlf))
if bad_host:
    raise SystemExit("FAIL: hardcoded host path in " + ", ".join(bad_host))
if bad_bin:
    raise SystemExit("FAIL: binary file in study dir: " + ", ".join(bad_bin))
if bad_lean:
    raise SystemExit("FAIL: banned Lean token in " + ", ".join(bad_lean))
print("Hygiene PASS (0 banned Lean tokens, 0 host leaks, 0 CRLF/U+2028, 0 binaries, 0 __pycache__)")
PY

echo "[3/6] Building pure-Init Lean v4.36.0 library, running leanchecker --fresh, CheckSignatures, and check_k1_certs..."
CHECK_OUT="$(mktemp)"
SIG_OUT="$(mktemp)"
CERT_OUT="$(mktemp)"
trap 'rm -f "$TMP_FOUND" "$TMP_LISTED" "$CHECK_OUT" "$SIG_OUT" "$CERT_OUT"' EXIT
(
    cd lean
    LEAN_NUM_THREADS=1 lake build
    lake env leanchecker --fresh K1GatherColumn.Check
    lake env lean K1GatherColumn/Check.lean >"$CHECK_OUT"
    lake env lean K1GatherColumn/CheckSignatures.lean >"$SIG_OUT"
    lake exe check_k1_certs >"$CERT_OUT"
)
CHECK_SHA="$(shasum -a 256 "$CHECK_OUT" | awk '{print $1}')"
SIG_SHA="$(shasum -a 256 "$SIG_OUT" | awk '{print $1}')"
CERT_SHA="$(shasum -a 256 "$CERT_OUT" | awk '{print $1}')"
if [ "$CHECK_SHA" != "e697461ced0972ee510d1f0cd02307c526af976d27c5416d6605a1e379bb5e64" ]; then
    echo "FAIL: Check.lean stdout sha256 mismatch: $CHECK_SHA" >&2
    exit 1
fi
if [ "$SIG_SHA" != "051bf69ef1565f87fe33efb2aba50880275801e86a421f6bd924f4b94a11c980" ]; then
    echo "FAIL: CheckSignatures.lean stdout sha256 mismatch: $SIG_SHA" >&2
    exit 1
fi
if [ "$CERT_SHA" != "893946dd7252d683fa0bc990b4f570c8ee66f975beb09d116e3752a910d166c0" ]; then
    echo "FAIL: check_k1_certs stdout sha256 mismatch: $CERT_SHA" >&2
    exit 1
fi
grep -q "SIGNATURE_AND_AXIOM_AUDIT_PASSED" "$SIG_OUT"
grep -q "ALL_K1_LEAN_CERT_CHECKS_PASSED" "$CERT_OUT"
echo "Lean v4.36.0 + leanchecker --fresh + CheckSignatures + check_k1_certs PASS"

echo "[4/6] Running 3-mode isolated Python exact-Fraction verifier (-I -B, -I -O -B, -I -B -W error)..."
VERDICT_PRE="$(shasum -a 256 data/k1_verdict.json | awk '{print $1}')"
OUT1="$(mktemp)"
OUT2="$(mktemp)"
OUT3="$(mktemp)"
ERR1="$(mktemp)"
ERR2="$(mktemp)"
ERR3="$(mktemp)"
trap 'rm -f "$TMP_FOUND" "$TMP_LISTED" "$CHECK_OUT" "$SIG_OUT" "$CERT_OUT" "$OUT1" "$OUT2" "$OUT3" "$ERR1" "$ERR2" "$ERR3"' EXIT
python3 -I -B verify_k1_banked_sram.py --require-lean >"$OUT1" 2>"$ERR1"
python3 -I -O -B verify_k1_banked_sram.py --require-lean >"$OUT2" 2>"$ERR2"
python3 -I -B -W error verify_k1_banked_sram.py --require-lean >"$OUT3" 2>"$ERR3"
if [ -s "$ERR1" ] || [ -s "$ERR2" ] || [ -s "$ERR3" ]; then
    echo "FAIL: non-empty stderr during 3-mode verification" >&2
    cat "$ERR1" "$ERR2" "$ERR3" >&2
    exit 1
fi
diff -u "$OUT1" "$OUT2"
diff -u "$OUT1" "$OUT3"
VERDICT_POST="$(shasum -a 256 data/k1_verdict.json | awk '{print $1}')"
if [ "$VERDICT_PRE" != "$VERDICT_POST" ]; then
    echo "FAIL: data/k1_verdict.json modified during read-only verification" >&2
    exit 1
fi
PY_OUT_SHA="$(shasum -a 256 "$OUT1" | awk '{print $1}')"
if [ "$PY_OUT_SHA" != "7099b8919e2813b08dbe563d6ca21e4505695d493758e87cfe7e7b45f95e5de8" ]; then
    echo "FAIL: 3-mode Python stdout sha256 mismatch: $PY_OUT_SHA" >&2
    exit 1
fi
echo "3-mode -I parity PASS (stdout sha256: $PY_OUT_SHA)"

echo "[5/6] Running pinned 81-case kind-pinned Aletheia #171-#175 fault suite..."
FAULT_OUT="$(python3 -I -B verify_k1_banked_sram.py --require-lean --fault-test)"
echo "$FAULT_OUT"
python3 -I -B - "$FAULT_OUT" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("fault_test") != "PASS" or d.get("passed") != 81 or d.get("total") != 81 or d.get("distinct_codes") != 60:
    raise SystemExit(f"FAIL: unexpected fault summary {d}")
PY

echo "[6/6] Grading data/k1_verdict.json and running vendored counterfactual-harness self-test..."
python3 -I -B -c 'import runpy, sys; sys.path.insert(0, "vendor"); sys.argv = ["counterfactual_harness", "grade", "data/k1_verdict.json"]; runpy.run_module("counterfactual_harness", run_name="__main__")' >"$OUT1"
python3 -I -B - "$OUT1" <<'PY'
import json, sys
g = json.loads(open(sys.argv[1], encoding="utf-8").read())
if g.get("all_gates_passed") is not True or g.get("final_score") != "0.506168912660":
    raise SystemExit(f"FAIL: unexpected harness grade {g}")
print(f"counterfactual-harness CLI PASS (all_gates_passed=True, final_score={g['final_score']})")
PY
python3 -I -B -c 'import runpy, sys; sys.path.insert(0, "vendor"); sys.argv = ["counterfactual_harness", "self-test"]; runpy.run_module("counterfactual_harness", run_name="__main__")' >"$OUT1" 2>"$ERR1"
if grep -vE '^(network isolation: unavailable|[[:space:]]*)$' "$ERR1" >/dev/null 2>&1; then
    cat "$ERR1" >&2
    exit 1
fi
python3 -I -B - "$OUT1" <<'PY'
import json, sys
s = json.loads(open(sys.argv[1], encoding="utf-8").read())
if s.get("all_passed") is not True or s.get("faults_planted") != 13 or s.get("faults_rejected") != 13:
    raise SystemExit(f"FAIL: unexpected harness self-test {s}")
print(f"counterfactual-harness self-test PASS ({s['faults_rejected']}/{s['faults_planted']} faults rejected)")
PY

shasum -a 256 --strict -c SHA256SUMS >/dev/null
echo "ALL_K1_R4_CHECKS_PASSED"
