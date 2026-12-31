import K1GatherColumn.AffineLattice
import K1GatherColumn.Apple7Map

/-
K1 / CertRunner: compiled checks.  `checkTable8192` is the function covered by
`checkTable8192_sound`; the remaining lines recompute concrete values and include two controls
that must fail.
-/

namespace K1GatherColumn

/-- Every stride `s < p` and every base: at most `bound` of `32` lanes on one bank. -/
def checkShortStrides (T : Nat → Nat) (N p bound : Nat) : Bool :=
  (List.range (p - 1)).all (fun s' => (List.range N).all (fun x =>
    decide (runCount T N (T x) (s' + 1) 32 x ≤ bound)))

/-- Largest same-field load over all banks and fields. -/
def maxBankLoad (B p : Nat) (f : Nat → Nat) : Nat :=
  (List.range B).foldl (fun m b => (List.range p).foldl (fun m j => max m (bankLoad B p f b j)) m) 0

/-- Largest number of distinct fields on one bank. -/
def maxFieldSpread (B p : Nat) (f : Nat → Nat) : Nat :=
  (List.range B).foldl (fun m b => max m (fieldSpread B p f b)) 0

/-- Print one line and stop with a nonzero exit code when the check fails. -/
def report (name : String) (ok : Bool) : IO Unit := do
  if ok then
    IO.println s!"PASS {name}"
  else
    IO.println s!"FAIL {name}"
    (← IO.getStdout).flush
    IO.Process.exit 1

end K1GatherColumn

open K1GatherColumn in
def main : IO Unit := do
  report "g256 has 256 entries" (g256.size == 256)
  report "checkTable8192 g256 7: every in-range progression on 8192 words has W <= 7"
    (checkTable8192 g256 7)
  report "control: checkTable8192 g256 6 is rejected" (!checkTable8192 g256 6)
  report "control: the swizzle (23, 31) is rejected at bound 7 on 8192 words"
    (!checkTable oldSwizzle 8192 32 7)
  report "table16: W <= 4 on 256 words" (checkTable table16 256 16 4)
  report "apple7 (32, 41, 16): H = 16 and W = 4"
    (maxBankLoad 32 41 (apple7Bank 32 41 16) == 16 && maxFieldSpread 32 41 (apple7Bank 32 41 16) == 4)
  report "apple7 (32, 41, 16): in-range progressions have load <= 16, and <= 4 for strides below 41"
    (checkTable (apple7Bank 32 41 16) (32 * 41) 32 16
      && checkShortStrides (apple7Bank 32 41 16) (32 * 41) 41 4)
  report "apple7 (32, 41, 16): base 173, stride 13 has load 4 on bank 2"
    (laneLoad (32 * 41) 32 (apple7Bank 32 41 16) 13 173 2 == 4)
  report "apple7 (32, 66, 8): H = 8 and W = 9"
    (maxBankLoad 32 66 (apple7Bank 32 66 8) == 8 && maxFieldSpread 32 66 (apple7Bank 32 66 8) == 9)
  report "apple7 (32, 66, 8): in-range progressions have load <= 9"
    (checkTable (apple7Bank 32 66 8) (32 * 66) 32 9)
  report "swizzle (23, 31) on 66 fields: bank 9 holds 18 fields" (fieldSpread 32 66 oldSwizzle 9 == 18)
  IO.println "ALL_K1_LEAN_CERT_CHECKS_PASSED"
