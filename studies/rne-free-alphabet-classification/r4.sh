#!/usr/bin/env bash
# Offline check of the whole bundle. Usage: ./r4.sh
# Reads the bundle, builds Lean in lean/.lake, removes that build, and changes nothing else.
set -euo pipefail
export LC_ALL=C
unset CDPATH BASH_ENV ENV LEAN_PATH LEAN_SRC_PATH LEAN_SYSROOT LEAN_CC LAKE_HOME LAKE ELAN_TOOLCHAIN 2>/dev/null || true

EXPECTED_COUNT=58
EXPECTED_TREE_SHA="b3224c2d41bca42879a1ea9e9adaa580c21941679ae64f18e60d77becb7689d6"
EXPECTED_VERDICT_SHA="5139ce9372f18b43a5b2d2c15ae4ea6260ceabdbd37fef1aedfce0ffafd17869"
EXPECTED_RECEIPT_SHA="228354c75a3d2715f540c3a2db0d94bbc83c28dca7153bb5e91d0dec31b96045"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

# Some Linux images have sha256sum but not shasum. Both take the same options after "-a 256".
if ! command -v shasum > /dev/null 2>&1; then
  shasum() { shift 2; sha256sum "$@"; }
fi

# Clean absolute path. Every component is checked, and only the macOS system links are followed.
plain_path() {
  local raw="$1" out="" part rest
  case "$raw" in /*) ;; *) raw="$PWD/$raw" ;; esac
  rest="${raw#/}/"
  while [ -n "$rest" ]; do
    part="${rest%%/*}"
    rest="${rest#*/}"
    case "$part" in
      ""|.) continue ;;
      ..) out="${out%/*}"; continue ;;
    esac
    out="$out/$part"
    if [ -L "$out" ]; then
      case "$out:$(readlink "$out")" in
        /tmp:private/tmp|/tmp:/private/tmp|/var:private/var|/var:/private/var|/etc:private/etc|/etc:/private/etc)
          out="/private$out" ;;
        *) return 1 ;;
      esac
    fi
  done
  printf '%s\n' "${out:-/}"
}

sha_of() { shasum -a 256 "$1" | awk '{ print $1 }'; }

# Names relative to the bundle, sorted. The type test runs first, so nothing here opens a pipe or a device.
only_plain() {
  local bad
  bad="$(find "$ROOT" ! -type d ! -type f -print)"
  [ -z "$bad" ] || fail "not a regular file or folder: $bad"
}

list_files() {
  find "$ROOT" -type f ! -path "$ROOT/SHA256SUMS" -print | awk -v n="${#ROOT}" '{ print substr($0, n + 2) }' | sort
}

list_dirs() {
  find "$ROOT" -mindepth 1 -type d -print | awk -v n="${#ROOT}" '{ print substr($0, n + 2) }' | sort
}

parent_dirs() { awk '{ p = $0; while (sub(/\/[^\/]*$/, "", p)) print p }' | sort -u; }

# run_clean NAME COMMAND...: stdout goes to NAME.out. A bad exit or any byte on stderr is a failure.
run_clean() {
  local name="$1"
  shift
  if ! "$@" > "$WORK/$name.out" 2> "$WORK/$name.err"; then
    head -c 4000 "$WORK/$name.out" >&2
    head -c 4000 "$WORK/$name.err" >&2
    echo "FAIL: step $name failed" >&2
    return 1
  fi
  if [ -s "$WORK/$name.err" ]; then
    head -c 4000 "$WORK/$name.err" >&2
    echo "FAIL: step $name wrote to stderr" >&2
    return 1
  fi
}

wait_all() {
  local pid bad=0
  for pid in "$@"; do
    wait "$pid" || bad=1
  done
  [ "$bad" -eq 0 ] || fail "a parallel step failed"
}

harness() {
  python3 -I -B -c 'import sys, runpy; sys.path.insert(0, "vendor"); sys.argv = ["counterfactual_harness"] + sys.argv[1:]; runpy.run_module("counterfactual_harness", run_name="__main__")' "$@"
}

WORK=""
MADE_LAKE=0
ROOT=""
# True only for a real folder in a real folder. A link or a pipe under that name is not the build made here.
lake_is_plain() {
  [ ! -L "$ROOT/lean" ] && [ ! -L "$ROOT/lean/.lake" ] && [ -d "$ROOT/lean/.lake" ]
}

cleanup() {
  local pids
  pids="$(jobs -p)"
  if [ -n "$pids" ]; then
    kill $pids 2>/dev/null || true
    wait 2>/dev/null || true
  fi
  if [ -n "$WORK" ]; then rm -rf "$WORK"; fi
  if [ "$MADE_LAKE" -eq 1 ] && [ -n "$ROOT" ] && lake_is_plain; then rm -rf "$ROOT/lean/.lake"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# One strict reader and one strict comparison for every JSON document. Bad input ends in one line, never a traceback.
STRICT='
import hashlib, json, sys

def no_float(token):
    raise SystemExit("check failed: binary number in JSON")

def pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise SystemExit("check failed: duplicate JSON key")
        out[key] = value
    return out

def read(path):
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read()
    except (OSError, ValueError):
        raise SystemExit("check failed: unreadable text " + path) from None

def parse(text):
    try:
        return json.loads(text, parse_float=no_float, parse_constant=no_float, object_pairs_hook=pairs)
    except (ValueError, RecursionError):
        raise SystemExit("check failed: malformed JSON") from None

def load(path):
    return parse(read(path))

def same(got, want):
    """Equal types, key sets, lengths and values at every level, so 1 never stands in for true."""
    if type(got) is not type(want):
        return False
    if type(want) is dict:
        return got.keys() == want.keys() and all(same(got[k], want[k]) for k in want)
    if type(want) is list:
        return len(got) == len(want) and all(same(x, y) for x, y in zip(got, want))
    return got == want

def need(cond, text):
    if not cond:
        raise SystemExit("check failed: " + text)
'

CONFIG_CHECK="$STRICT"'
need(same(load("lean/lake-manifest.json"), {
    "version": "1.3.0", "packagesDir": ".lake/packages", "packages": [], "name": "rne_free_alphabet",
    "lakeDir": ".lake", "fixedToolchain": False}), "Lean package list")
need(read("lean/lakefile.toml") == """name = "rne_free_alphabet"
version = "0.1.0"
defaultTargets = ["RneFreeAlphabet"]
moreLeanArgs = ["-DwarningAsError=true"]

[leanOptions]
autoImplicit = false

[[lean_lib]]
name = "RneFreeAlphabet"
moreLeanArgs = ["-DwarningAsError=true"]

[[lean_lib]]
name = "Audit"
roots = ["VerifyAxioms", "CheckSignatures"]
moreLeanArgs = ["-DwarningAsError=true"]
""", "Lean options and targets")
print("LEAN_CONFIG_OK targets=2 packages=0")
'

# The whole verifier report. VERDICT stands for the pinned digest of the verdict file.
REPORT_WANT='{
 "classification": {"down": {"free_with_empty_set": 2749, "maximal_free": 123, "minimal_by_size": [51, 122, 2],
   "not_free": 1045827, "patterns_all_needed": 7}, "up": {"free_with_empty_set": 611, "maximal_free": 85,
   "minimal_by_size": [25, 523, 1], "not_free": 1047965, "patterns_all_needed": 10}},
 "decisions": {"down": {"collisions_checked": 175, "free_sets_decided": 123, "sharp_quartets": [[3, 5, 7, 15],
   [3, 7, 9, 19]]}, "set_up_free_down_free": [[[1, 3], false, true], [[3, 5], true, true], [[5, 7, 9, 13], false,
   true]], "up": {"collisions_checked": 549, "free_sets_decided": 85, "sharp_quartets": [[5, 6, 7, 18]]}},
 "decoys": {"direction_traps": {"calls": 544, "no_cases": 109, "no_hits": 109, "trap_hits": 0, "traps": 406,
   "yes_cases": 29, "yes_hits": 29}, "order_traps": {"calls": 760, "no_cases": 380, "no_hits": 380, "trap_hits":
   0, "traps": 325, "yes_cases": 55, "yes_hits": 55}, "quartet_traps": {"calls": 149, "no_cases": 120, "no_hits":
   120, "trap_hits": 0, "traps": 3, "yes_cases": 26, "yes_hits": 26}, "triple_traps": {"calls": 830, "no_cases":
   120, "no_hits": 120, "trap_hits": 0, "traps": 645, "yes_cases": 65, "yes_hits": 65}},
 "double_family": {"bits_at_128": 111, "classes_at_10": "858", "classes_at_128":
   "1856333674626772700391800852182968", "duality_words_compared": 65534, "largest_class_at_128":
   352870329957600, "lengths": 129},
 "fp32_controls": {"controls": 7, "panels": 7},
 "frames": 1379,
 "hardware": {"bit_mismatches": 0, "distinct_rows_all_seeds": [1024, 1024, 1024, 858, 11, 858, 1024],
   "distinct_rows_seeds_divisible_by_4": [1024, 1024, 1024, 757, 11], "recorded_words_matched":
   {"apple7_metal_add": 245936, "apple7_metal_fma": 1200, "apple7_metal_simdgroup_matrix": 1200,
   "arm64_scalar_fadd": 245936}, "words_matched_by_digest_per_other_arm": 244736},
 "lean": {"axiom_sets": {"none": 25, "propext": 25, "propext, Quot.sound": 210}, "modules": 24, "theorems": 260,
   "tree": {"files": 30, "sha256": "76315fb1ea7c4c47468c2e2e72616c23fda9ed6504bf19aec124b9cb481dfb7f"}},
 "manifest": {"entries": 58},
 "mixed_pairs": {"drift_negative_zero_positive": [376, 272, 376], "pairs": 1024, "pairs_also_spelled_out": 90,
   "single_steps_compared": 41440},
 "prose": {"README.md": {"citations": 17}, "THEOREM_AND_PROOFS.md": {"citations": 17}},
 "provenance": {"sha256": "03f2078ad65a1ddd0d70910dc78ec2d4c8abad4fe3ae4586f05595320111c508"},
 "schema": "k2.verifier_report.v1",
 "sources": {"generate_k2_witnesses.py": {"imports": 7, "write_calls": 1}, "generator_scope": {"score_words": 0},
   "verify_k2_rne_alphabets.py": {"imports": 16, "write_calls": 1}},
 "status": "PASS",
 "symmetries": {"binade_shift": {"cases": 32, "held": 32}, "grid_shift": {"cases": 256, "held": 256},
   "odd_factor": {"cases": 21, "held": 21}, "sign_flip": {"cases": 32, "held": 32}, "word_reversal": {"cases":
   128, "held": 128}},
 "tree": {"files": 59, "folders": 7},
 "vendor": {"files": 12},
 "verdict": {"final_score": "1.000000000000", "gates_passed": 4, "score_is_exact": true, "sha256": "VERDICT"}
}'

REPORT_CHECK="$STRICT"'
want = parse(sys.argv[2])
want["verdict"]["sha256"] = sys.argv[3]
need(same(load(sys.argv[1]), want), "verifier report")
print("REPORT_OK score=" + want["verdict"]["final_score"] + " frames=" + str(want["frames"]))
'

GRADE_CHECK="$STRICT"'
def gate(bound, detail, metric):
    return {"bound": bound, "detail": detail, "metric": metric, "passed": True}

need(same(load(sys.argv[1]), {
    "schema": "counterfactual_harness.grade.v1", "all_gates_passed": True, "eps": "1/20",
    "final_score": "1.000000000000", "ungated_score": "1.000000000000", "score_is_exact": True,
    "gates": {
        "decoy_collapse": gate("<= 1/10", "decoy collapsed", "0"),
        "equivariance": gate("<= 0", "5 perturbations held", "0"),
        "frame_parity": gate("== 1379", "counts match", "1379"),
        "positive_control": gate(">= 1", "control detected", "1"),
    },
    "normalized_slices": {"direction_traps": "1", "order_traps": "1", "quartet_traps": "1", "triple_traps": "1"},
    "slice_count": 4, "slices_above_ceiling": [], "smoothed_product": "194481/160000",
    "verdict_sha256": sys.argv[2]}), "grade")
print("GRADE_OK score=1.000000000000 gates=4/4")
'

SELFTEST_CHECK="$STRICT"'
ids = """symlink_escape non_regular_file_read decoy_does_not_collapse mirror_flip_changes_answer
gain_shift_changes_answer positive_control_missed frame_count_mismatch claim_without_prerequisite context_cliff_breach
weak_slice_hidden_by_mean scratch_survives_purge staged_input_tampered isolation_claim_is_false""".split()
need(same(load(sys.argv[1]), {
    "schema": "counterfactual_harness.self_test.v1", "all_passed": True, "faults_planted": 13, "faults_rejected": 13,
    "checks": {name: {"fault_rejected": True, "clean_case_accepted": True} for name in ids}}), "harness self-test")
print("SELFTEST_OK faults=13/13")
'

FAULT_CHECK="$STRICT"'
doc = load(sys.argv[1])
need(type(doc) is dict and type(doc.get("results")) is list, "fault report")
rows = doc["results"]
need(same({k: v for k, v in doc.items() if k != "results"}, {
    "schema": "k2.fault_report.v1", "status": "PASS", "faults_total": 278, "faults_caught": 278,
    "clean_copies_accepted": 278, "distinct_kinds": 121}), "fault counts")
need(len(rows) == 278 and all(type(r) is dict and r.keys() == {"kind", "name"} and type(r["kind"]) is str
                             and type(r["name"]) is str for r in rows), "fault rows")
need(len({r["name"] for r in rows}) == 278 and len({r["kind"] for r in rows}) == 121, "distinct faults")
text = json.dumps(rows, sort_keys=True, separators=(",", ":"))
need(hashlib.sha256(text.encode("ascii")).hexdigest()
     == "aa113f0977c85450df41b7491b2bd73b2a15d5b103e9da7e9deb3b731c804b76", "fault names")
print("FAULTS_OK caught=278/278 clean=278 kinds=121")
'

stage1() {
  echo "=== [1/5] File types, file set and digests ==="
  local dir bad manifest names tree sums name abs=()
  [ ! -L "$0" ] || fail "symlinked script"
  dir="$(dirname "$0")"
  [ ! -L "$dir" ] || fail "symlinked bundle folder"
  ROOT="$(plain_path "$dir")" || fail "symlink in the path of the bundle"
  [ -d "$ROOT" ] && [ -f "$ROOT/r4.sh" ] || fail "bundle root not found"
  only_plain
  [ ! -e "$ROOT/lean/.lake" ] || fail "lean/.lake already exists, a cold build is required"

  manifest="$ROOT/SHA256SUMS"
  [ -f "$manifest" ] || fail "SHA256SUMS missing"
  bad="$(grep -vE '^[0-9a-f]{64}  [A-Za-z0-9_][A-Za-z0-9_./-]*$' "$manifest" || true)"
  [ -z "$bad" ] || fail "malformed line in SHA256SUMS"
  [ -z "$(tail -c 1 "$manifest")" ] || fail "SHA256SUMS has no final newline"
  names="$(awk '{ print $2 }' "$manifest")"
  bad="$(printf '%s\n' "$names" | grep -E '(^|/)\.\.?(/|$)|//|/$' || true)"
  [ -z "$bad" ] || fail "path traversal in SHA256SUMS"
  [ "$names" = "$(printf '%s\n' "$names" | sort -u)" ] || fail "SHA256SUMS is not strictly sorted"
  [ "$(wc -l < "$manifest" | tr -d ' ')" = "$EXPECTED_COUNT" ] || fail "expected $EXPECTED_COUNT entries"
  [ "$names" = "$(list_files)" ] || fail "file set differs from SHA256SUMS"
  [ "$(printf '%s\n' "$names" | parent_dirs)" = "$(list_dirs)" ] || fail "unexpected folder in bundle"

  # The digest of all lines but the one for this script is pinned here.
  [ "$(grep -vc '  r4\.sh$' "$manifest")" = "$((EXPECTED_COUNT - 1))" ] || fail "r4.sh is not listed exactly once"
  tree="$(grep -v '  r4\.sh$' "$manifest" | shasum -a 256 | awk '{ print $1 }')"
  [ "$tree" = "$EXPECTED_TREE_SHA" ] || fail "tree digest $tree differs from the pinned one"
  while IFS= read -r name; do abs+=("$ROOT/$name"); done <<< "$names"
  sums="$(shasum -a 256 "${abs[@]}" | awk -v n="${#ROOT}" '{ print substr($0, 1, 66) substr($0, n + 68) }')"
  [ "$sums" = "$(cat "$manifest")" ] || fail "a file differs from SHA256SUMS"
  [ "$(sha_of "$ROOT/data/k2_verdict.json")" = "$EXPECTED_VERDICT_SHA" ] || fail "verdict digest"
  [ "$(sha_of "$ROOT/data/k2_lean_axioms_receipt.txt")" = "$EXPECTED_RECEIPT_SHA" ] || fail "receipt digest"

  WORK="$(mktemp -d "${TMPDIR:-/tmp}/k2_r4.XXXXXX")"
  cp "$manifest" "$WORK/SHA256SUMS.orig"
  printf '%s\n' "$sums" | cmp -s - "$WORK/SHA256SUMS.orig" || fail "SHA256SUMS changed during the first stage"
  cd "$ROOT"
  [ "$(cat lean/lean-toolchain)" = "leanprover/lean4:v4.36.0" ] || fail "unexpected Lean toolchain"
  python3 -I -B -c "$CONFIG_CHECK"
  echo "MANIFEST_OK files=$EXPECTED_COUNT tree=$tree"
}

stage2() {
  echo "=== [2/5] Exact verifier in three Python modes, and the grader ==="
  local v=src/verify_k2_rne_alphabets.py
  run_clean mode1 python3 -I -B "$v" & local p1=$!
  run_clean mode2 python3 -I -O -B "$v" & local p2=$!
  run_clean mode3 python3 -I -B -W error "$v" & local p3=$!
  run_clean grade harness grade data/k2_verdict.json & local p4=$!
  wait_all "$p1" "$p2" "$p3" "$p4"
  cmp "$WORK/mode1.out" "$WORK/mode2.out"
  cmp "$WORK/mode1.out" "$WORK/mode3.out"
  echo "VERIFIER_OK modes=3 sha256=$(sha_of "$WORK/mode1.out")"
  # The self-test may say that the host has no network sandbox. Nothing else is accepted on stderr.
  harness self-test > "$WORK/selftest.out" 2> "$WORK/selftest.err" || fail "harness self-test"
  if grep -vqE '^network isolation: [a-z]+$' "$WORK/selftest.err"; then fail "harness self-test stderr"; fi
  python3 -I -B -c "$REPORT_CHECK" "$WORK/mode1.out" "$REPORT_WANT" "$EXPECTED_VERDICT_SHA"
  python3 -I -B -c "$GRADE_CHECK" "$WORK/grade.out" "$EXPECTED_VERDICT_SHA"
  python3 -I -B -c "$SELFTEST_CHECK" "$WORK/selftest.out"
}

stage3() {
  echo "=== [3/5] Planted faults in three Python modes ==="
  local v=src/verify_k2_rne_alphabets.py
  run_clean fault1 python3 -I -B "$v" --fault-test & local p1=$!
  run_clean fault2 python3 -I -O -B "$v" --fault-test & local p2=$!
  run_clean fault3 python3 -I -B -W error "$v" --fault-test & local p3=$!
  wait_all "$p1" "$p2" "$p3"
  cmp "$WORK/fault1.out" "$WORK/fault2.out"
  cmp "$WORK/fault1.out" "$WORK/fault3.out"
  python3 -I -B -c "$FAULT_CHECK" "$WORK/fault1.out"
}

# Non-unsafe, non-partial constants of the library, for the second kernel.
LIST_NAMES='import Lean
import RneFreeAlphabet
open Lean in
run_cmd do
  let env ← getEnv
  let mine := env.header.moduleNames.map (`RneFreeAlphabet).isPrefixOf
  for (n, c) in env.constants.map₁.toList do
    if let some i := env.getModuleIdxFor? n then
      if mine[i.toNat]! && !c.isUnsafe && !c.isPartial then IO.println n
'

second_kernel() {
  local bin total
  bin="$(cd "$(dirname "$(lake env which lean)")" && pwd)"
  if [ ! -x "$bin/leanexport" ] || [ ! -x "$bin/nanoda_bin" ]; then
    echo "NANODA_SKIPPED not installed with this Lean toolchain"
    return 0
  fi
  printf '%s' "$LIST_NAMES" > "$WORK/List.lean"
  run_clean names lake env lean "$WORK/List.lean"
  sort -o "$WORK/names.out" "$WORK/names.out"
  total="$(wc -l < "$WORK/names.out" | tr -d ' ')"
  tr '\n' ' ' < "$WORK/names.out" | xargs lake env "$bin/leanexport" RneFreeAlphabet -- > "$WORK/export.out" 2> "$WORK/export.err"
  [ ! -s "$WORK/export.err" ] || fail "leanexport wrote to stderr"
  printf '{"export_file_path":"%s","use_stdin":false,"permitted_axioms":["propext","Quot.sound"],"unpermitted_axiom_hard_error":true,"nat_extension":true,"string_extension":true,"num_threads":4,"print_success_message":true}\n' "$WORK/export.out" > "$WORK/nanoda.json"
  "$bin/nanoda_bin" "$WORK/nanoda.json" > "$WORK/nanoda.out" 2>&1 || { head -c 2000 "$WORK/nanoda.out" >&2; fail "nanoda"; }
  grep -qE 'Checked 3894 declarations with no typechecker errors' "$WORK/nanoda.out" || fail "nanoda count"
  echo "NANODA_OK exported=$total checked=3894 errors=0"
}

stage4() {
  echo "=== [4/5] Cold Lean build, axioms, signature audit and kernel replay ==="
  export LEAN_NUM_THREADS=1
  [ ! -e lean/.lake ] && [ ! -L lean/.lake ] || fail "lean/.lake appeared before the build"
  MADE_LAKE=1
  cd "$ROOT/lean"
  run_clean build lake build
  echo "LAKE_BUILD_OK"
  run_clean axioms lake env lean -DwarningAsError=true VerifyAxioms.lean & local p1=$!
  run_clean signatures lake env lean -DwarningAsError=true CheckSignatures.lean & local p2=$!
  run_clean build_audit lake build VerifyAxioms CheckSignatures & local p3=$!
  wait_all "$p1" "$p2" "$p3"
  if grep -qE 'Classical\.choice|sorryAx|ofReduceBool|trustCompiler' "$WORK/axioms.out"; then fail "forbidden axiom"; fi
  [ "$(cat "$WORK/signatures.out")" = 'modules=25 constants=2018 theorems=260 definitions_locked=196 headlines=40 instances=4
RNE_CHECK_SIGNATURES_ALL_OK=1' ] || fail "signature audit"
  cat "$WORK/signatures.out"
  run_clean fresh1 lake env leanchecker --fresh RneFreeAlphabet & p1=$!
  run_clean fresh2 lake env leanchecker --fresh VerifyAxioms & p2=$!
  run_clean fresh3 lake env leanchecker --fresh CheckSignatures & p3=$!
  second_kernel
  wait_all "$p1" "$p2" "$p3"
  echo "LEANCHECKER_FRESH_OK=3/3"
  { cat "$WORK/axioms.out"; echo "leanchecker_fresh_exit=0"; } > "$WORK/receipt.txt"
  cd "$ROOT"
  cmp data/k2_lean_axioms_receipt.txt "$WORK/receipt.txt"
  echo "AXIOM_RECEIPT_OK theorems=260 choice=0 sorry=0"
}

stage5() {
  echo "=== [5/5] Bundle unchanged ==="
  lake_is_plain || fail "lean/.lake is no longer the build folder made by this run"
  rm -rf "$ROOT/lean/.lake"
  if [ -e "$ROOT/lean/.lake" ] || [ -L "$ROOT/lean/.lake" ]; then fail "lean/.lake is still present"; fi
  MADE_LAKE=0
  only_plain
  cmp "$WORK/SHA256SUMS.orig" "$ROOT/SHA256SUMS" || fail "SHA256SUMS changed during the run"
  awk '{ print $2 }' "$WORK/SHA256SUMS.orig" > "$WORK/names.txt"
  list_files > "$WORK/names_now.txt"
  # Both sides are files, because diff may spool a pipe into /tmp.
  diff "$WORK/names.txt" "$WORK/names_now.txt" >&2 || fail "file set changed during the run"
  [ "$(parent_dirs < "$WORK/names.txt")" = "$(list_dirs)" ] || fail "folder appeared during the run"
  shasum -a 256 --strict -c "$WORK/SHA256SUMS.orig" > "$WORK/final.out" 2>&1 || fail "a file changed during the run"
  echo "BUNDLE_UNCHANGED_OK files=$EXPECTED_COUNT"
}

main() {
  stage1
  stage2
  stage3
  stage4
  stage5
  echo "R4_ALL_CHECKS_PASSED"
}

main "$@"
exit 0
