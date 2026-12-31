import Lean
import K1GatherColumn.Check

/-
K1 / CheckSignatures: the type of every headline theorem is compared with an expected type written
out below, by syntactic equality including binder names; then the dependencies of every constant of
the proof library are collected and compared with the two allowed ones.
-/

namespace K1GatherColumn.Signatures

open Lean Meta Elab Command

/-- Fail unless the declared type of `name` is syntactically equal to `expected`. -/
def checkType (name : Name) (expected : Expr) : MetaM Unit := do
  let some info := (← getEnv).find? name
    | throwError "missing theorem {name}"
  let .thmInfo _ := info
    | throwError "{name} is not a theorem"
  unless info.levelParams.isEmpty do
    throwError "{name} has unexpected universe parameters"
  unless Expr.equal info.type expected do
    throwError "signature mismatch for {name}\nexpected{indentExpr expected}\nfound{indentExpr info.type}"

/-- Marker declared once the type of `thm` has been confirmed. -/
def markerName (thm : Name) : Name := `K1GatherColumn.Signatures.confirmed ++ thm

/-- `expect_type thm : type` checks the declared type of `thm` and then declares its marker. -/
elab "expect_type " id:ident " : " ty:term : command => do
  let name ← liftTermElabM do
    let name ← realizeGlobalConstNoOverloadWithInfo id
    let e ← Term.elabType ty
    Term.synthesizeSyntheticMVarsNoPostponing
    let e ← instantiateMVars e
    if e.hasMVar || e.hasFVar then throwError "expected type of {name} is not closed"
    checkType name e
    return name
  elabCommand (← `(def $(mkIdent (`_root_ ++ markerName name)) : Unit := ()))

set_option linter.unusedVariables false

/-! ## Expected types -/

section Expected
open K1GatherColumn

expect_type balancedLayout_iff_feasibleMatrix :
    ∀ {B p h k : Nat} (hB : 0 < B) (hBp : B ≤ p)
    (hk : k < B),
    (∃ L : BalancedLayout B p, sameFieldConflictLe L.f h ∧ gatherConflictLe L.f k) ↔
      FeasibleMatrix B p h k

expect_type forest_bound :
    ∀ (N : Nat) (es : List (Nat × Nat))
    (hes : ∀ e, e ∈ es → e.1 < N ∧ e.2 < N),
    ∃ lab : Nat → Nat, (∀ v, v < N → lab v < N) ∧ (∀ e, e ∈ es → lab e.1 = lab e.2) ∧
      N ≤ classCount N lab + es.length

expect_type deficit_edge_lower :
    ∀ {B p h d c : Nat} (D : Nat → Nat → Nat) (e : Nat → Nat)
    (hh : 0 < h) (hB : B = c * (h / Nat.gcd h d))
    (hrow : ∀ b, b < B → sumN p (D b) = d)
    (hcol : ∀ j, j < p → sumN B (fun b => D b j) = h * e j),
    B + cntN p (fun j => decide (0 < e j)) ≤ c + posCount B p D

expect_type feasible_imp_threshold :
    ∀ {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (_hqp : q * h < p)
    (_hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h)
    (hF : FeasibleMatrix (q * h) p h k),
    h ≤ q * d + Nat.gcd h d

expect_type apple7_41_obstructed :
    ¬ FeasibleMatrix 32 41 16 3

expect_type apple7_41_layout_ge_4 :
    ∀ (L : BalancedLayout 32 41) (hH : sameFieldConflictLe L.f 16),
    ¬ gatherConflictLe L.f 3

expect_type apple7_41_local_partition_exists :
    9 + 9 + 14 = 32 ∧ (16 - 9) + (16 - 9) + (16 - 14) = 16 ∧ 9 ≤ 16 ∧ 14 ≤ 16

expect_type threshold_imp_feasible :
    ∀ {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (hqp : q * h < p)
    (_hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h)
    (hthr : h ≤ q * d + Nat.gcd h d),
    FeasibleMatrix (q * h) p h k

expect_type feasible_k_succ :
    ∀ {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (hqp : q * h < p)
    (_hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h),
    FeasibleMatrix (q * h) p h (k + 1)

expect_type bounded_gather_minimax_iff :
    ∀ {q h p k d : Nat} (hq : 2 ≤ q) (hh : 2 ≤ h) (hqp : q * h < p)
    (hkq : k < q * h) (hdh : d < h) (hpd : p + d = k * h),
    (FeasibleMatrix (q * h) p h k ↔ h ≤ q * d + Nat.gcd h d) ∧
      FeasibleMatrix (q * h) p h (k + 1)

expect_type apple7Addr_row_preserving :
    ∀ {B p h : Nat} (hh : 0 < h) (hd : h ∣ B),
    (∀ x, apple7Addr B p h x / B = x / B) ∧
    (∀ x, x < B * p →
      apple7Addr B p h x < B * p ∧ apple7Inv B p h x < B * p ∧
      apple7Inv B p h (apple7Addr B p h x) = x ∧ apple7Addr B p h (apple7Inv B p h x) = x)

expect_type apple7AddrFin_bijective :
    ∀ {B p h : Nat} (hh : 0 < h) (hd : h ∣ B),
    Function.Injective (apple7AddrFin (B := B) (p := p) hh hd) ∧
      Function.Surjective (apple7AddrFin (B := B) (p := p) hh hd)

expect_type apple7Bank_H_le :
    ∀ {B p h : Nat} (hh : 0 < h) (hd : h ∣ B) (hp : 0 < p)
    (hg : Nat.gcd B p ∣ h) (b j : Nat),
    bankLoad B p (apple7Bank B p h) b j ≤ h

expect_type apple7Bank_W_le :
    ∀ {B p h : Nat} (hh : 0 < h) (hd : h ∣ B) (hp : 0 < p)
    (hg : Nat.gcd B p ∣ h) (b : Nat) (hb : b < B),
    fieldSpread B p (apple7Bank B p h) b ≤ (p + h - Nat.gcd B p + h - 1) / h

expect_type apple7_41_h16_optimal :
    (∀ b j, bankLoad 32 41 (apple7Bank 32 41 16) b j ≤ 16) ∧
    (∀ b, b < 32 → fieldSpread 32 41 (apple7Bank 32 41 16) b ≤ 4) ∧
    ¬ FeasibleMatrix 32 41 16 3

expect_type apple7_41_h8_optimal :
    (∀ b j, bankLoad 32 41 (apple7Bank 32 41 8) b j ≤ 8) ∧
    (∀ b, b < 32 → fieldSpread 32 41 (apple7Bank 32 41 8) b ≤ 6)

expect_type apple7_66_h8_optimal :
    (∀ b j, bankLoad 32 66 (apple7Bank 32 66 8) b j ≤ 8) ∧
    (∀ b, b < 32 → fieldSpread 32 66 (apple7Bank 32 66 8) b ≤ 9) ∧
    fieldSpread 32 66 oldSwizzle 9 = 18

expect_type apple7_66_h16_optimal :
    (∀ b j, bankLoad 32 66 (apple7Bank 32 66 16) b j ≤ 16) ∧
    (∀ b, b < 32 → fieldSpread 32 66 (apple7Bank 32 66 16) b ≤ 5)

expect_type apple7_41_sharpness_witness :
    [0, 7, 24, 31].map (fun i => 173 + i * 13) = [173, 264, 485, 576] ∧
    [173, 264, 485, 576].map (apple7Bank 32 41 16) = [2, 2, 2, 2]

expect_type old_wrap_32768_32way :
    (wrapProgression 32768 0 1025).Nodup ∧
    (∀ x, x ∈ wrapProgression 32768 0 1025 → oldSwizzle x = 0)

expect_type old_wrap_8192_10way :
    (wrapProgression 8192 0 372).Nodup ∧
    ∃ bk, bk < 32 ∧ 10 ≤ (wrapProgression 8192 0 372).countP (fun x => decide (oldSwizzle x = bk))

expect_type old_wrap_8192_16way :
    (wrapProgression 8192 4176 2761).Nodup ∧
    ∃ bk, bk < 32 ∧
      16 ≤ (wrapProgression 8192 4176 2761).countP (fun x => decide (oldSwizzle x = bk))

expect_type lamInf_spec :
    ∀ {B c : Nat} (hB : 1 ≤ B),
    1 ≤ lamInf B c ∧ ShortVec B c (lamInf B c) ∧
      ∀ r, 1 ≤ r → ShortVec B c r → lamInf B c ≤ r

expect_type affine2d_collinear_cross_zero :
    ∀ {B c : Nat} (_hc : Nat.gcd c B = 1) {a a' v v' : Int}
    (ha : 0 ≤ a ∧ a < B) (ha' : 0 ≤ a' ∧ a' < B) (hv : 0 ≤ v ∧ v < B) (hv' : 0 ≤ v' ∧ v' < B)
    (h : (B : Int) ^ 2 ∣ a * v' - a' * v),
    a * v' = a' * v

expect_type affine2d_exact_law :
    ∀ {B c : Nat} (hB : 2 ≤ B) (hc : Nat.gcd c B = 1),
    (∀ s b bk, 1 ≤ s → s < B ^ 2 → b < B ^ 2 →
      laneLoad (B ^ 2) B (affine2d B c) s b bk ≤ (B - 1) / lamInf B c + 1) ∧
    (∃ s b bk, 1 ≤ s ∧ s < B ^ 2 ∧ b < B ^ 2 ∧
      laneLoad (B ^ 2) B (affine2d B c) s b bk = (B - 1) / lamInf B c + 1)

expect_type affine2d_pow4_unit_gap :
    ∀ {m c : Nat} (hm : 2 ≤ m) (hc : c % 2 = 1),
    lamInf (4 ^ m) c < 2 ^ m ∧
    ∃ s b bk, 1 ≤ s ∧ s < (4 ^ m) ^ 2 ∧ b < (4 ^ m) ^ 2 ∧
      2 ^ m + 2 ≤ laneLoad ((4 ^ m) ^ 2) (4 ^ m) (affine2d (4 ^ m) c) s b bk

expect_type affine2d_pow4_attained :
    ∀ {m : Nat} (hm : 2 ≤ m),
    lamInf (4 ^ m) (2 ^ m - 1) = 2 ^ m - 1 ∧
    (∀ s b bk, 1 ≤ s → s < (4 ^ m) ^ 2 → b < (4 ^ m) ^ 2 →
      laneLoad ((4 ^ m) ^ 2) (4 ^ m) (affine2d (4 ^ m) (2 ^ m - 1)) s b bk ≤ 2 ^ m + 2) ∧
    (∃ s b bk, 1 ≤ s ∧ s < (4 ^ m) ^ 2 ∧ b < (4 ^ m) ^ 2 ∧
      laneLoad ((4 ^ m) ^ 2) (4 ^ m) (affine2d (4 ^ m) (2 ^ m - 1)) s b bk = 2 ^ m + 2)

expect_type affine2d_16_opt :
    (∀ c, c % 2 = 1 → ∃ s b bk, 1 ≤ s ∧ s < 256 ∧ b < 256 ∧
      6 ≤ laneLoad 256 16 (affine2d 16 c) s b bk) ∧
    (∀ s b bk, 1 ≤ s → s < 256 → b < 256 → laneLoad 256 16 (affine2d 16 3) s b bk ≤ 6)

expect_type affine2d_32_5 :
    lamInf 32 5 = 5 ∧
    (∀ s b bk, 1 ≤ s → s < 1024 → b < 1024 → laneLoad 1024 32 (affine2d 32 5) s b bk ≤ 7) ∧
    (∃ s b bk, 1 ≤ s ∧ s < 1024 ∧ b < 1024 ∧ laneLoad 1024 32 (affine2d 32 5) s b bk = 7)

expect_type affine3d_8192_floor_8 :
    ∀ (c1 c2 : Fin 32),
    ∃ s b, 1 ≤ s ∧ b + 7 * s < 8192 ∧
      ∀ i : Fin 8, affine3d c1.val c2.val (b + i.val * s) = affine3d c1.val c2.val b

expect_type nonaffine_16_beats_affine :
    (∀ s b bk, 1 ≤ s → s < 256 → b < 256 → bk < 16 → laneLoad 256 16 table16 s b bk ≤ 4) ∧
    (∀ c, c % 2 = 1 → ∃ s b bk, 1 ≤ s ∧ s < 256 ∧ b < 256 ∧
      6 ≤ laneLoad 256 16 (affine2d 16 c) s b bk)

expect_type g256_size :
    g256.size = 256

expect_type checkTable8192_sound :
    ∀ {g : Array Nat} {bound : Nat} (_hsize : g.size = 256)
    (h : checkTable8192 g bound = true),
    ∀ s b bk, 1 ≤ s → s < 8192 → b < 8192 → bk < 32 →
      (List.range 32).countP (fun i => decide (b + i * s < 8192) &&
        decide (((b + i * s) + g[(b + i * s) / 32]!) % 32 = bk)) ≤ bound

/-! ## The definitions the statements rest on -/

theorem lock_FeasibleMatrix (B p h k : Nat) : FeasibleMatrix B p h k =
    ∃ A : Fin B → Fin p → Nat,
      (∀ b, ((List.finRange p).map (A b)).sum = p) ∧
      (∀ j, ((List.finRange B).map (fun b => A b j)).sum = B) ∧
      (∀ b j, A b j ≤ h) ∧
      (∀ b, (List.finRange p).countP (fun j => decide (0 < A b j)) ≤ k) := rfl

theorem lock_BalancedLayout (B p : Nat) (L : BalancedLayout B p) (b : Fin B) :
    ((List.finRange B).flatMap (fun r => (List.finRange p).map (fun j => (r, j)))).countP
      (fun rj => decide (L.f rj.1 rj.2 = b)) = p := L.balanced b

theorem lock_sameFieldConflictLe (B p h : Nat) (f : Fin B → Fin p → Fin B) : sameFieldConflictLe f h =
    ∀ b j, (List.finRange B).countP (fun r => decide (f r j = b)) ≤ h := rfl

theorem lock_gatherConflictLe (B p k : Nat) (f : Fin B → Fin p → Fin B) : gatherConflictLe f k =
    ∀ (j : Fin B → Fin p) (r : Fin B → Fin B), Function.Injective j →
      ∀ b : Fin B, (List.finRange B).countP (fun i => decide (f (r i) (j i) = b)) ≤ k := rfl

theorem lock_apple7Bank (B p h x : Nat) : apple7Bank B p h x =
    ((x - x % B) + ((x % B) / h) * h + (((x - x % B) % p + x % B) % h)) % B := rfl

theorem lock_bankLoad (B p b j : Nat) (f : Nat → Nat) : bankLoad B p f b j =
    (List.range B).countP (fun r => decide (f (r * p + j) = b)) := rfl

theorem lock_fieldSpread (B p b : Nat) (f : Nat → Nat) : fieldSpread B p f b =
    (List.range p).countP (fun j =>
      (List.range B).any (fun r => decide (f (r * p + j) = b))) := rfl

theorem lock_wrapProgression (N b s : Nat) : wrapProgression N b s =
    (List.range 32).map (fun i => (b + i * s) % N) := rfl

theorem lock_oldSwizzle (x : Nat) : oldSwizzle x = (x + 23 * (x / 32) + 31 * (x / 1024)) % 32 := rfl

theorem lock_affine2d (B c x : Nat) : affine2d B c x = (x + c * (x / B)) % B := rfl

theorem lock_affine3d (c1 c2 x : Nat) :
    affine3d c1 c2 x = (x + c1 * (x / 32) + c2 * (x / 1024)) % 32 := rfl

theorem lock_laneLoad (N L s b bk : Nat) (T : Nat → Nat) : laneLoad N L T s b bk =
    (List.range L).countP
      (fun i => decide (b + i * s < N) && decide (T (b + i * s) = bk)) := rfl

theorem lock_ShortVec (B c r : Nat) : ShortVec B c r =
    ∃ u v : Int, (u ≠ 0 ∨ v ≠ 0) ∧ u.natAbs ≤ r ∧ v.natAbs ≤ r ∧ (v + c * u) % B = 0 := rfl

theorem lock_table16 (x : Nat) : table16 x =
    (x + (#[0, 8, 11, 13, 9, 6, 0, 10, 6, 2, 1, 4, 13, 4, 13, 4] : Array Nat)[x / 16]!) % 16 := rfl

end Expected

/-! ## Dependency audit -/

/-- Modules of the proof library. -/
def proofModules : List Name :=
  [`K1GatherColumn.Basic, `K1GatherColumn.DeficitGraph, `K1GatherColumn.Obstruction,
   `K1GatherColumn.IntervalCompletion, `K1GatherColumn.Apple7Map, `K1GatherColumn.AffineLattice,
   `K1GatherColumn.Check]

/-- Headline theorems; each must have passed `expect_type` above. -/
def headlines : List Name :=
  [`K1GatherColumn.balancedLayout_iff_feasibleMatrix,
   `K1GatherColumn.forest_bound,
   `K1GatherColumn.deficit_edge_lower,
   `K1GatherColumn.feasible_imp_threshold,
   `K1GatherColumn.apple7_41_obstructed,
   `K1GatherColumn.apple7_41_layout_ge_4,
   `K1GatherColumn.apple7_41_local_partition_exists,
   `K1GatherColumn.threshold_imp_feasible,
   `K1GatherColumn.feasible_k_succ,
   `K1GatherColumn.bounded_gather_minimax_iff,
   `K1GatherColumn.apple7Addr_row_preserving,
   `K1GatherColumn.apple7AddrFin_bijective,
   `K1GatherColumn.apple7Bank_H_le,
   `K1GatherColumn.apple7Bank_W_le,
   `K1GatherColumn.apple7_41_h16_optimal,
   `K1GatherColumn.apple7_41_h8_optimal,
   `K1GatherColumn.apple7_66_h8_optimal,
   `K1GatherColumn.apple7_66_h16_optimal,
   `K1GatherColumn.apple7_41_sharpness_witness,
   `K1GatherColumn.old_wrap_32768_32way,
   `K1GatherColumn.old_wrap_8192_10way,
   `K1GatherColumn.old_wrap_8192_16way,
   `K1GatherColumn.lamInf_spec,
   `K1GatherColumn.affine2d_collinear_cross_zero,
   `K1GatherColumn.affine2d_exact_law,
   `K1GatherColumn.affine2d_pow4_unit_gap,
   `K1GatherColumn.affine2d_pow4_attained,
   `K1GatherColumn.affine2d_16_opt,
   `K1GatherColumn.affine2d_32_5,
   `K1GatherColumn.affine3d_8192_floor_8,
   `K1GatherColumn.nonaffine_16_beats_affine,
   `K1GatherColumn.g256_size,
   `K1GatherColumn.checkTable8192_sound]

/-- Definition locks proved above. -/
def defLocks : List Name :=
  [`K1GatherColumn.Signatures.lock_FeasibleMatrix,
   `K1GatherColumn.Signatures.lock_BalancedLayout,
   `K1GatherColumn.Signatures.lock_sameFieldConflictLe,
   `K1GatherColumn.Signatures.lock_gatherConflictLe,
   `K1GatherColumn.Signatures.lock_apple7Bank,
   `K1GatherColumn.Signatures.lock_bankLoad,
   `K1GatherColumn.Signatures.lock_fieldSpread,
   `K1GatherColumn.Signatures.lock_wrapProgression,
   `K1GatherColumn.Signatures.lock_oldSwizzle,
   `K1GatherColumn.Signatures.lock_affine2d,
   `K1GatherColumn.Signatures.lock_affine3d,
   `K1GatherColumn.Signatures.lock_laneLoad,
   `K1GatherColumn.Signatures.lock_ShortVec,
   `K1GatherColumn.Signatures.lock_table16]

/-- The only dependencies a proof-library constant may have. -/
def allowed : List Name := [`propext, `Quot.sound]

/-- Names rejected explicitly; the first is assembled so that this file stays token-clean. -/
def forbidden : List Name :=
  [Name.mkSimple ("sor" ++ "ryAx"), `Lean.ofReduceBool, `Lean.trustCompiler]

run_cmd liftTermElabM do
  let env ← getEnv
  for m in proofModules do
    unless env.header.moduleNames.contains m do throwError "module {m} is not loaded"
  for t in headlines do
    unless env.contains (markerName t) do throwError "signature of {t} was not confirmed"
  for t in defLocks do
    unless env.contains t do throwError "definition lock {t} is missing"
    for a in ← collectAxioms t do
      unless allowed.contains a do throwError "definition lock {t} did not check"
  let mut audited : Nat := 0
  let mut nForbidden : Nat := 0
  let mut nChoice : Nat := 0
  for (c, _) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? c | continue
    unless proofModules.contains env.header.moduleNames[idx.toNat]! do continue
    audited := audited + 1
    for a in ← collectAxioms c do
      if a == `Classical.choice then
        nChoice := nChoice + 1
        logError m!"{c} depends on {a}"
      else if forbidden.contains a || !allowed.contains a then
        nForbidden := nForbidden + 1
        logError m!"{c} depends on {a}"
  if audited == 0 then throwError "nothing was audited"
  unless nForbidden == 0 && nChoice == 0 do
    throwError "audit failed: {nForbidden} forbidden, {nChoice} Classical.choice"
  logInfo m!"SIGNATURE_AND_AXIOM_AUDIT_PASSED ({audited} constants, {nForbidden} forbidden axioms, {nChoice} Classical.choice)"

end K1GatherColumn.Signatures
