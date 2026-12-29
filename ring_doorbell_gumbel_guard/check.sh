#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

echo "== [1/4] Pure-Init Lean 4.36.0 build + axiom audit + leanchecker --fresh =="
(
  cd "$SCRIPT_DIR/lean"
  lake build >"$TMP_DIR/lean_build.log" 2>&1
  thm_count="$(grep -c '^theorem ' RingDoorbellGumbelGuard.lean)"
  ax_free_count="$(grep -c 'does not depend on any axioms' "$TMP_DIR/lean_build.log")"
  if [[ "$thm_count" -ne "$ax_free_count" ]]; then
    echo "ERROR: theorem count ($thm_count) != axiom-free count ($ax_free_count)" >&2
    cat "$TMP_DIR/lean_build.log" >&2
    exit 1
  fi
  if grep -q 'depends on axioms:' "$TMP_DIR/lean_build.log"; then
    echo "ERROR: non-empty axiom dependency detected" >&2
    grep 'depends on axioms:' "$TMP_DIR/lean_build.log" >&2
    exit 1
  fi
  echo "Lean build PASS: ${ax_free_count}/${thm_count} theorems with [] axioms"

  LEANCHECKER_BIN="${LEANCHECKER:-}"
  if [[ -z "$LEANCHECKER_BIN" ]]; then
    if command -v leanchecker >/dev/null 2>&1; then
      LEANCHECKER_BIN="$(command -v leanchecker)"
    elif [[ -x "$HOME/.local/bin/leanchecker" ]]; then
      LEANCHECKER_BIN="$HOME/.local/bin/leanchecker"
    fi
  fi
  if [[ -n "$LEANCHECKER_BIN" ]]; then
    LEAN_LIBDIR="$(lean --print-libdir)"
    LEAN_PATH="$SCRIPT_DIR/lean/.lake/build/lib/lean:$LEAN_LIBDIR" \
      "$LEANCHECKER_BIN" --fresh RingDoorbellGumbelGuard
    echo "leanchecker --fresh RingDoorbellGumbelGuard PASS"
  elif [[ "${ALLOW_MISSING_LEANCHECKER:-0}" == "1" ]]; then
    echo "NOTE: leanchecker not found on PATH; standalone replay skipped (ALLOW_MISSING_LEANCHECKER=1)"
  else
    echo "ERROR: leanchecker not found on PATH; the standalone --fresh replay is part of the documented suite." >&2
    echo "       Install leanchecker, set LEANCHECKER=<path>, or set ALLOW_MISSING_LEANCHECKER=1 to skip it explicitly." >&2
    exit 1
  fi
)

echo "== [2/4] Exact stdlib Python verifier (3-mode R4 parity + 72 mutants) =="
python3 -I -B "$SCRIPT_DIR/verify.py" --cert "$SCRIPT_DIR/certificate.json" >"$TMP_DIR/py_1.txt"
python3 -I -O -B "$SCRIPT_DIR/verify.py" --cert "$SCRIPT_DIR/certificate.json" >"$TMP_DIR/py_2.txt"
python3 -I -B -W error "$SCRIPT_DIR/verify.py" --cert "$SCRIPT_DIR/certificate.json" >"$TMP_DIR/py_3.txt"
diff -u "$TMP_DIR/py_1.txt" "$TMP_DIR/py_2.txt"
diff -u "$TMP_DIR/py_1.txt" "$TMP_DIR/py_3.txt"
echo "Python 3-mode R4 parity PASS"

echo "== [3/4] Independent C11 verifier (-O3 -pedantic & ASan/UBSan) =="
gcc -std=c11 -O3 -Wall -Wextra -Werror -pedantic \
  "$SCRIPT_DIR/verify.c" -o "$TMP_DIR/verify_c_o3"
gcc -std=c11 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -pedantic \
  "$SCRIPT_DIR/verify.c" -o "$TMP_DIR/verify_c_san"

"$TMP_DIR/verify_c_o3" "$SCRIPT_DIR/certificate.json" >"$TMP_DIR/c_o3.txt"
"$TMP_DIR/verify_c_san" "$SCRIPT_DIR/certificate.json" >"$TMP_DIR/c_san.txt"
diff -u "$TMP_DIR/py_1.txt" "$TMP_DIR/c_o3.txt"
diff -u "$TMP_DIR/py_1.txt" "$TMP_DIR/c_san.txt"
echo "Python <-> C11 (O3 + ASan/UBSan) byte-identical parity PASS"

echo "== [4/4] C11 -O3 throughput benchmark =="
"$TMP_DIR/verify_c_o3" "$SCRIPT_DIR/certificate.json" --bench 200
cat "$TMP_DIR/py_1.txt"
