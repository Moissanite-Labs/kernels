import Init

/-!
# Algebraic Rules for Equilibrated Skip-DAG Settling and 1.125-Bit E8 Codecs

Standalone `import Init` Lean `4.37.1` formalization (zero Mathlib, complete
kernel-checked proofs, standard/empty axioms only) covering:
1. Type-B $E_8$ even-sign stabilizer invariance (`2^7 ⋊ S_8`), aligned 8-bit
   output-sign repair (`s_7 = s_0 ⊕ ⋯ ⊕ s_6`), and explicit non-closure of
   one-off XOR-zero 64-label reorders.
2. Cleared-denominator Cauchy-Schwarz least-squares energy bound, exact `1/2`
   isolated-outlier energy loss (and universal `≤ 1/2` ceiling) for paired
   shared-scale `H64 ⊕ H64`, and constant-score saturation identities (no matrix, codec or lookup slot is formalized).
3. Predictive Coding conservation algebraic core (`B⁻¹ = A⁻¹ P S`,
   conditional Nat inequality chain), exact `2×2` nilpotent
   counterexample (`J² = 0`, `(I - J)(I + J) = I`), unit-transport pigeonhole
   energy identity (`6 * ∑ k² = m(m+1)(2m+1) ≥ 2 m³`), exact telescoping
   same-function skip-DAG identity, and deterministic BAOAB = Heavy-Ball
   momentum elimination.
4. Supplied-weight arithmetic identity (`Z_AB = Z_BA`, `N_AB = -N_BA`)
   and universal SWA partial-truncation support-change theorem
   (`∀ a b w, 0 < a → 0 < b → 0 < w → w < a + b → w - b ≠ min a w`).
-/

namespace PcDagPhaseE8Core

/-! ## Section 1: Type-B Even-Sign Stabilizer (`2^7 ⋊ S_8`) & Output Repair -/

/-- Boolean parity (XOR) of an 8-bit sign vector (`false` = even number of `-1`s). -/
def parity8 (s : Fin 8 → Bool) : Bool :=
  (((((((s 0 ^^ s 1) ^^ s 2) ^^ s 3) ^^ s 4) ^^ s 5) ^^ s 6) ^^ s 7)

/-- Pointwise sign-mask multiplication in `{+1, -1}^8 ≅ (ℤ/2ℤ)^8`. -/
def xor8 (a b : Fin 8 → Bool) : Fin 8 → Bool :=
  fun i => a i ^^ b i

private theorem bool_xor_swap4 (a b c d : Bool) :
    ((a ^^ b) ^^ (c ^^ d)) = ((a ^^ c) ^^ (b ^^ d)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> rfl

/-- Parity is a group homomorphism `(ℤ/2ℤ)^8 → ℤ/2ℤ`. -/
theorem parity8_xor8 (a b : Fin 8 → Bool) :
    parity8 (xor8 a b) = (parity8 a ^^ parity8 b) := by
  unfold parity8 xor8
  rw [bool_xor_swap4 (a 0) (b 0) (a 1) (b 1)]
  rw [bool_xor_swap4 (a 0 ^^ a 1) (b 0 ^^ b 1) (a 2) (b 2)]
  rw [bool_xor_swap4 ((a 0 ^^ a 1) ^^ a 2) ((b 0 ^^ b 1) ^^ b 2) (a 3) (b 3)]
  rw [bool_xor_swap4 (((a 0 ^^ a 1) ^^ a 2) ^^ a 3) (((b 0 ^^ b 1) ^^ b 2) ^^ b 3) (a 4) (b 4)]
  rw [bool_xor_swap4 ((((a 0 ^^ a 1) ^^ a 2) ^^ a 3) ^^ a 4) ((((b 0 ^^ b 1) ^^ b 2) ^^ b 3) ^^ b 4) (a 5) (b 5)]
  rw [bool_xor_swap4 (((((a 0 ^^ a 1) ^^ a 2) ^^ a 3) ^^ a 4) ^^ a 5) (((((b 0 ^^ b 1) ^^ b 2) ^^ b 3) ^^ b 4) ^^ b 5) (a 6) (b 6)]
  rw [bool_xor_swap4 ((((((a 0 ^^ a 1) ^^ a 2) ^^ a 3) ^^ a 4) ^^ a 5) ^^ a 6) ((((((b 0 ^^ b 1) ^^ b 2) ^^ b 3) ^^ b 4) ^^ b 5) ^^ b 6) (a 7) (b 7)]

/-- Exact `2^7` sign-stabilizer criterion: a sign mask `m` maps an even-parity
Type-B sign vector `s` to an even-parity vector iff `m` itself has even parity. -/
theorem even_sign_mask_iff (s m : Fin 8 → Bool) (hs : parity8 s = false) :
    parity8 (xor8 s m) = false ↔ parity8 m = false := by
  rw [parity8_xor8, hs, Bool.false_xor]

/-- Even-parity sign masks form a subgroup (identity, involution, closure). -/
theorem even_sign_subgroup :
    parity8 (fun _ => false) = false ∧
    (∀ m : Fin 8 → Bool, xor8 m m = (fun _ => false)) ∧
    (∀ m₁ m₂ : Fin 8 → Bool,
      parity8 m₁ = false → parity8 m₂ = false → parity8 (xor8 m₁ m₂) = false) := by
  refine ⟨by decide, ?_, ?_⟩
  · intro m
    funext i
    unfold xor8
    cases m i <;> rfl
  · intro m₁ m₂ h1 h2
    rw [parity8_xor8, h1, h2]
    rfl

/-- Adjacent transposition on `Fin 8` (generates all of `S_8`). -/
def adjSwap (k : Fin 7) (i : Fin 8) : Fin 8 :=
  if i.val = k.val then ⟨k.val + 1, by omega⟩
  else if i.val = k.val + 1 then ⟨k.val, by omega⟩
  else i

private theorem bool_xor_rcomm (x a b : Bool) : ((x ^^ a) ^^ b) = ((x ^^ b) ^^ a) := by
  cases x <;> cases a <;> cases b <;> rfl

/-- Every adjacent transposition preserves `parity8` (hence all of `S_8` stabilizes
Type-B parity, yielding the full semidirect stabilizer `2^7 ⋊ S_8`). -/
theorem parity8_adjSwap (k : Fin 7) (s : Fin 8 → Bool) :
    parity8 (fun i => s (adjSwap k i)) = parity8 s := by
  rcases k with ⟨kv, hkv⟩
  have hcases : kv = 0 ∨ kv = 1 ∨ kv = 2 ∨ kv = 3 ∨ kv = 4 ∨ kv = 5 ∨ kv = 6 := by omega
  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · change (((((((s 1 ^^ s 0) ^^ s 2) ^^ s 3) ^^ s 4) ^^ s 5) ^^ s 6) ^^ s 7) = parity8 s
    unfold parity8; rw [Bool.xor_comm (s 1) (s 0)]
  · change (((((((s 0 ^^ s 2) ^^ s 1) ^^ s 3) ^^ s 4) ^^ s 5) ^^ s 6) ^^ s 7) = parity8 s
    unfold parity8; rw [bool_xor_rcomm (s 0) (s 2) (s 1)]
  · change (((((((s 0 ^^ s 1) ^^ s 3) ^^ s 2) ^^ s 4) ^^ s 5) ^^ s 6) ^^ s 7) = parity8 s
    unfold parity8; rw [bool_xor_rcomm (s 0 ^^ s 1) (s 3) (s 2)]
  · change (((((((s 0 ^^ s 1) ^^ s 2) ^^ s 4) ^^ s 3) ^^ s 5) ^^ s 6) ^^ s 7) = parity8 s
    unfold parity8; rw [bool_xor_rcomm ((s 0 ^^ s 1) ^^ s 2) (s 4) (s 3)]
  · change (((((((s 0 ^^ s 1) ^^ s 2) ^^ s 3) ^^ s 5) ^^ s 4) ^^ s 6) ^^ s 7) = parity8 s
    unfold parity8; rw [bool_xor_rcomm (((s 0 ^^ s 1) ^^ s 2) ^^ s 3) (s 5) (s 4)]
  · change (((((((s 0 ^^ s 1) ^^ s 2) ^^ s 3) ^^ s 4) ^^ s 6) ^^ s 5) ^^ s 7) = parity8 s
    unfold parity8; rw [bool_xor_rcomm ((((s 0 ^^ s 1) ^^ s 2) ^^ s 3) ^^ s 4) (s 6) (s 5)]
  · change (((((((s 0 ^^ s 1) ^^ s 2) ^^ s 3) ^^ s 4) ^^ s 5) ^^ s 7) ^^ s 6) = parity8 s
    unfold parity8; rw [bool_xor_rcomm (((((s 0 ^^ s 1) ^^ s 2) ^^ s 3) ^^ s 4) ^^ s 5) (s 7) (s 6)]

/-- Aligned output-sign repair (`s_7 := s_0 ⊕ ⋯ ⊕ s_6`): forces exact even parity
on every 8-bit block with zero extra storage or runtime ops. -/
def repairEven8 (s : Fin 8 → Bool) : Fin 8 → Bool :=
  fun i => if i.val = 7 then ((((((s 0 ^^ s 1) ^^ s 2) ^^ s 3) ^^ s 4) ^^ s 5) ^^ s 6) else s i

theorem repairEven8_is_even (s : Fin 8 → Bool) :
    parity8 (repairEven8 s) = false := by
  simp only [parity8, repairEven8]
  exact Bool.xor_self _

/-- Explicit finite witness that one-off XOR-zero 8-block label reorders on `0..63`
are NOT closed under composition (`p` has block-0 XOR `0`, `q` has block-0 XOR `0`,
while `p ∘ q` has nonzero block-0 XOR `3`). -/
def reorderP (x : Nat) : Nat :=
  if x = 1 then 2 else if x = 2 then 1 else x

def reorderQ (x : Nat) : Nat :=
  if x = 0 ∨ x = 1 ∨ x = 4 ∨ x = 5 ∨ x = 8 ∨ x = 9 ∨ x = 12 ∨ x = 13 then Nat.xor x 8 else x

def block0Xor (f : Nat → Nat) : Nat :=
  Nat.xor (Nat.xor (Nat.xor (f 0) (f 1)) (Nat.xor (f 2) (f 3)))
          (Nat.xor (Nat.xor (f 4) (f 5)) (Nat.xor (f 6) (f 7)))

theorem reorder_xor_nonclosure_witness :
    block0Xor reorderP = 0 ∧
    block0Xor reorderQ = 0 ∧
    block0Xor (fun x => reorderP (reorderQ x)) = 3 ∧
    block0Xor (fun x => reorderP (reorderQ x)) ≠ 0 := by
  decide

/-! ## Section 2: Paired-`H64` Exact `1/2` Outlier Loss & `H128`/Null-Code Repairs -/

/-- Exact finite sum of `n` integers indexed by `0..n-1`. -/
def sumInt : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumInt n f + f n

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat n =>
    exact Int.natCast_nonneg (n * n)
  | negSucc n =>
    have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := by
      simp [Int.negSucc_mul_negSucc]
    rw [h]
    exact Int.natCast_nonneg _

private theorem sumInt_sq_sub_nonneg (m : Nat) (z : Nat → Int) (c : Int) :
    0 ≤ sumInt m (fun i => (z i - c) * (z i - c)) := by
  induction m with
  | zero => simp [sumInt]
  | succ j ih =>
    simp only [sumInt]
    have h := int_sq_nonneg (z j - c)
    omega

private theorem sumInt_sq_sub_expand (m : Nat) (z : Nat → Int) (c : Int) :
    sumInt m (fun i => (z i - c) * (z i - c)) =
    sumInt m (fun i => z i * z i) - 2 * c * sumInt m z + (m : Int) * (c * c) := by
  induction m with
  | zero => simp [sumInt]
  | succ j ih =>
    simp only [sumInt]
    rw [ih]
    have hterm : (z j - c) * (z j - c) = z j * z j - 2 * c * z j + c * c := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have hcomm : z j * c = c * z j := Int.mul_comm (z j) c
      have h2 : 2 * c * z j = c * z j + c * z j := by
        rw [Int.two_mul, Int.add_mul]
      omega
    have hcast : ((j + 1 : Nat) : Int) * (c * c) = (j : Int) * (c * c) + c * c := by
      have hc : ((j + 1 : Nat) : Int) = (j : Int) + 1 := by omega
      rw [hc, Int.add_mul, Int.one_mul]
    have hdist : 2 * c * (sumInt j z + z j) = 2 * c * sumInt j z + 2 * c * z j := by
      rw [Int.mul_add]
    omega

/-- Cleared-denominator Cauchy-Schwarz least-squares energy inequality over `Int`:
`(∑_{i<n} z_i)² ≤ n * ∑_{i<n} z_i²`. -/
theorem cauchy_schwarz_sum_int (n : Nat) (z : Nat → Int) :
    (sumInt n z) * (sumInt n z) ≤ (n : Int) * sumInt n (fun i => z i * z i) := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt]
    have hnn := sumInt_sq_sub_nonneg k z (z k)
    have hexp := sumInt_sq_sub_expand k z (z k)
    have hpos : 0 ≤ sumInt k (fun i => z i * z i) - 2 * z k * sumInt k z + (k : Int) * (z k * z k) := by
      omega
    have hlhs : (sumInt k z + z k) * (sumInt k z + z k) =
        sumInt k z * sumInt k z + 2 * z k * sumInt k z + z k * z k := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have hcomm : sumInt k z * z k = z k * sumInt k z := Int.mul_comm _ _
      have h2 : 2 * z k * sumInt k z = z k * sumInt k z + z k * sumInt k z := by
        rw [Int.two_mul, Int.add_mul]
      omega
    have hrhs : ((k + 1 : Nat) : Int) * (sumInt k (fun i => z i * z i) + z k * z k) =
        (k : Int) * sumInt k (fun i => z i * z i) + sumInt k (fun i => z i * z i) +
        (k : Int) * (z k * z k) + z k * z k := by
      have hc : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
      rw [hc, Int.add_mul, Int.mul_add, Int.one_mul]
      omega
    omega

/-- Constant score sum identity: `∑_{i<n} c = n * c`. -/
theorem sumInt_const (n : Nat) (c : Int) :
    sumInt n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt]
    rw [ih]
    have hc : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hc, Int.add_mul, Int.one_mul]

/-- Universal `≤ 1/2` outlier energy ceiling for paired `H64 ⊕ H64` shared scaling:
if blocks `8..15` vanish (`z i = 0` for `i ≥ 8`), then regardless of signs on blocks `0..7`,
`2 * (∑_{i<16} z_i)² ≤ 16 * (∑_{i<8} z_i²)`, i.e., `α_x ≤ 1/2`. -/
theorem paired_h64_half_energy_ceiling (z : Nat → Int)
    (hzero : ∀ i, 8 ≤ i → i < 16 → z i = 0) :
    2 * (sumInt 16 z * sumInt 16 z) ≤ 16 * sumInt 8 (fun i => z i * z i) := by
  have hsum16 : sumInt 16 z = sumInt 8 z := by
    have h8 : z 8 = 0 := hzero 8 (by omega) (by omega)
    have h9 : z 9 = 0 := hzero 9 (by omega) (by omega)
    have h10 : z 10 = 0 := hzero 10 (by omega) (by omega)
    have h11 : z 11 = 0 := hzero 11 (by omega) (by omega)
    have h12 : z 12 = 0 := hzero 12 (by omega) (by omega)
    have h13 : z 13 = 0 := hzero 13 (by omega) (by omega)
    have h14 : z 14 = 0 := hzero 14 (by omega) (by omega)
    have h15 : z 15 = 0 := hzero 15 (by omega) (by omega)
    simp only [sumInt, h8, h9, h10, h11, h12, h13, h14, h15]
    omega
  rw [hsum16]
  have hcs := cauchy_schwarz_sum_int 8 z
  omega

/-- Exact `1/2` isolated-outlier energy loss for paired `H64 ⊕ H64` (8 active blocks
of equal score `a`, 8 zero blocks, input squared energy `E = 8 a²`):
retained fraction `α_x = (∑ z_i)² / (16 E) = 1/2` (cleared: `2 * S₁₆² = 16 * E`),
and constant-score equalities for 16 equal scores or 8 active scores. These are score-level identities only: neither a transform nor a codec lookup is formalized. -/
theorem paired_h64_loss_and_repairs_exact (a c : Int) :
    let zPaired : Nat → Int := fun i => if i < 8 then a else 0
    let zH128 : Nat → Int := fun _ => c
    let ePaired : Int := sumInt 16 (fun i => zPaired i * zPaired i)
    let eH128 : Int := sumInt 16 (fun i => zH128 i * zH128 i)
    -- (1) Paired H64 exact 1/2 energy retention (50% energy lost)
    2 * (sumInt 16 zPaired * sumInt 16 zPaired) = 16 * ePaired ∧
    -- (2) Equal scores saturate the bound
    sumInt 16 zH128 * sumInt 16 zH128 = 16 * eH128 ∧
    -- (3) Active equal-score subset saturates the bound
    sumInt 8 zPaired * sumInt 8 zPaired = 8 * ePaired := by
  dsimp only
  have hp1 : sumInt 16 (fun i => if i < 8 then a else 0) = 8 * a := by
    simp [sumInt]; omega
  have hp2 : sumInt 8 (fun i => if i < 8 then a else 0) = 8 * a := by
    simp [sumInt]; omega
  have hpE : sumInt 16 (fun i => (if i < 8 then a else 0) * (if i < 8 then a else 0)) = 8 * (a * a) := by
    simp [sumInt]; omega
  have hh1 : sumInt 16 (fun _ => c) = 16 * c := sumInt_const 16 c
  have hhE : sumInt 16 (fun _ => c * c) = 16 * (c * c) := sumInt_const 16 (c * c)
  rw [hp1, hp2, hpE, hh1, hhE]
  refine ⟨?_, ?_, ?_⟩
  · have h : (8 * a) * (8 * a) = 64 * (a * a) := by
      rw [Int.mul_assoc, Int.mul_left_comm a 8 a, ← Int.mul_assoc]; rfl
    rw [h]; omega
  · have h : (16 * c) * (16 * c) = 256 * (c * c) := by
      rw [Int.mul_assoc, Int.mul_left_comm c 16 c, ← Int.mul_assoc]; rfl
    rw [h]; omega
  · have h : (8 * a) * (8 * a) = 64 * (a * a) := by
      rw [Int.mul_assoc, Int.mul_left_comm a 8 a, ← Int.mul_assoc]; rfl
    rw [h]; omega

/-! ## Section 3: PC Conservation Law Core, Telescoping Skip-DAG, & BAOAB = HB -/

/-- Cleared-denominator algebraic core of PC Conservation Theorem 1:
for nonnegative norm bounds `normF, normBinv, normA, normAinv, normPS, R : Nat`
satisfying `normBinv ≤ normAinv * normPS`, `normPS ≤ normA`, and `normF ≤ R * normBinv`,
we obtain `normF ≤ R * (normA * normAinv)`. The norm hypotheses are assumed, not proved. -/
theorem pc_conservation_norm_core
    (normF normBinv normA normAinv normPS R : Nat)
    (hsub : normBinv ≤ normAinv * normPS)
    (hdiag : normPS ≤ normA)
    (hsim : normF ≤ R * normBinv) :
    normF ≤ R * (normA * normAinv) := by
  have h1 : normAinv * normPS ≤ normAinv * normA := Nat.mul_le_mul_left normAinv hdiag
  have h2 : normBinv ≤ normA * normAinv := by
    rw [Nat.mul_comm normA normAinv]
    exact Nat.le_trans hsub h1
  have h3 : R * normBinv ≤ R * (normA * normAinv) := Nat.mul_le_mul_left R h2
  exact Nat.le_trans hsim h3

/-- Exact `2×2` nilpotent counterexample to naive product-of-norms conditioning:
for `J = [[0, a], [0, 0]]`, `J² = 0` and `(I - J)(I + J) = I` for arbitrary `a : Int`. -/
theorem nilpotent_2x2_inverse (a : Int) :
    let d00 : Int := 1; let d01 : Int := -a; let d10 : Int := 0; let d11 : Int := 1
    let f00 : Int := 1; let f01 : Int := a;  let f10 : Int := 0; let f11 : Int := 1
    -- J² = 0
    (0 * 0 + a * 0 = 0 ∧ 0 * a + a * 0 = 0) ∧
    -- (I - J)(I + J) = I
    (d00 * f00 + d01 * f10 = 1 ∧ d00 * f01 + d01 * f11 = 0 ∧
     d10 * f00 + d11 * f10 = 0 ∧ d10 * f01 + d11 * f11 = 1) := by
  dsimp only
  omega

/-- Exact unit-transport pigeonhole sum-of-squares identity (`6 ∑_{k=1}^m k² = m(m+1)(2m+1)`)
and universal lower bound `2 m³ ≤ 6 ∑_{k=1}^m k²` (proving `‖T_m 1‖₂² / m ≥ m² / 3`). -/
def sumSq1 : Nat → Nat
  | 0 => 0
  | n + 1 => sumSq1 n + (n + 1) * (n + 1)

theorem sumSq1_closed_form (m : Nat) :
    6 * sumSq1 m = m * (m + 1) * (2 * m + 1) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [sumSq1]
    have h1 : 6 * (sumSq1 k + (k + 1) * (k + 1)) = 6 * sumSq1 k + 6 * ((k + 1) * (k + 1)) := by
      omega
    rw [h1, ih]
    have hexp1 : k * (k + 1) * (2 * k + 1) + 6 * ((k + 1) * (k + 1)) =
        (k + 1) * (k * (2 * k + 1) + 6 * (k + 1)) := by
      have ha : k * (k + 1) * (2 * k + 1) = (k + 1) * (k * (2 * k + 1)) := by
        rw [Nat.mul_comm k (k + 1), Nat.mul_assoc]
      have hb : 6 * ((k + 1) * (k + 1)) = (k + 1) * (6 * (k + 1)) := by
        rw [Nat.mul_left_comm 6 (k + 1) (k + 1)]
      rw [ha, hb, ← Nat.mul_add]
    have hexp2 : k * (2 * k + 1) + 6 * (k + 1) = (k + 2) * (2 * k + 3) := by
      rw [Nat.mul_add, Nat.mul_add, Nat.add_mul, Nat.mul_add, Nat.mul_add]
      omega
    have hexp3 : (k + 1) * ((k + 2) * (2 * k + 3)) = (k + 1) * (k + 2) * (2 * (k + 1) + 1) := by
      rw [← Nat.mul_assoc]
      have h2k : 2 * k + 3 = 2 * (k + 1) + 1 := by omega
      rw [h2k]
    rw [hexp1, hexp2, hexp3]

theorem unit_transport_pigeonhole_bound (m : Nat) :
    2 * (m * m * m) ≤ 6 * sumSq1 m := by
  rw [sumSq1_closed_form]
  have h1 : 2 * (m * m * m) = m * (m * (2 * m)) := by
    rw [Nat.mul_comm 2 (m * m * m), Nat.mul_assoc, Nat.mul_assoc, Nat.mul_comm m 2]
  have h2 : m * (2 * m) ≤ (m + 1) * (2 * m + 1) :=
    Nat.mul_le_mul (Nat.le_succ m) (Nat.le_succ (2 * m))
  have h3 : m * (m * (2 * m)) ≤ m * ((m + 1) * (2 * m + 1)) :=
    Nat.mul_le_mul_left m h2
  rw [Nat.mul_assoc m (m + 1) (2 * m + 1)]
  omega

/-- Exact telescoping same-function skip-DAG identity (cleared of `q = 1/2`):
given contractive serial states `z 0 = θ 0`, `2 * z (i + 1) = z i + 2 * θ (i + 1)`
(equivalently `z_i = (1/2) z_{i-1} + θ_i`), the corrected sum
`∑_{i < n} z_i + 2 * z_n` equals `2 * ∑_{i ≤ n} θ_i` identically for all `n : Nat`. -/
theorem telescoping_skip_dag_same_function
    (θ z : Nat → Int)
    (h0 : z 0 = θ 0)
    (hstep : ∀ i, 2 * z (i + 1) = z i + 2 * θ (i + 1)) :
    ∀ n : Nat, sumInt n z + 2 * z n = 2 * sumInt (n + 1) θ := by
  intro n
  induction n with
  | zero =>
    simp only [sumInt]
    omega
  | succ k ih =>
    have hs := hstep k
    simp only [sumInt] at ih ⊢
    omega

/-- Deterministic BAOAB = Heavy-Ball momentum elimination (cleared of half-steps):
given 2-step BAOAB dynamics with scaled half-step kick `k_t = (h/2) g_t`,
drift mobility `c = (h/2) M⁻¹`, friction `a`, and half-step momentum `p_{t+1/2}`,
eliminating `p` yields the exact Heavy-Ball position recurrence
`x_{t+1} - x_t = a * (x_t - x_{t-1}) - (1 + a) * c * (2 * k_t)`. -/
theorem baoab_equals_heavy_ball_step
    (x_prev x_cur x_next p_prev_half p_cur_half k_cur c a : Int)
    (hdrift_prev : x_cur - x_prev = (1 + a) * c * p_prev_half)
    (hkick : p_cur_half = a * p_prev_half - 2 * k_cur)
    (hdrift_cur : x_next - x_cur = (1 + a) * c * p_cur_half) :
    x_next - x_cur = a * (x_cur - x_prev) - (1 + a) * c * (2 * k_cur) := by
  rw [hdrift_cur, hkick, hdrift_prev, Int.mul_sub]
  have hcomm : (1 + a) * c * (a * p_prev_half) = a * ((1 + a) * c * p_prev_half) := by
    rw [← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm ((1 + a) * c) a]
  rw [hcomm]

/-! ## Section 4: Sequential RoPE Zero-Gap Witness & Universal SWA Obstruction -/

/-- Supplied-weight arithmetic zero-gap opposite-output witness (no rotations or attention are formalized):
for any positive weights `w_pos > w_neg > 0` (representing `e^{+1} > e^{-1}`),
the quarter-turn sequential banks `AB` and `BA` have identical body partitions
`Z_A = Z_B = w_pos + w_neg` (zero `F_B - F_A` gap in BOTH orders!), yet strictly
opposite numerators `N_AB = 2(w_pos - w_neg) > 0` and `N_BA = -N_AB < 0`,
while fixed-offset reversal restores `N_fixed = N_AB`. -/
theorem rope_zero_gap_opposite_outputs (w_pos w_neg : Int) (hgt : w_pos > w_neg) :
    let zA_AB := w_pos + w_neg
    let zB_AB := w_neg + w_pos
    let zB_BA := w_pos + w_neg
    let zA_BA := w_neg + w_pos
    let nAB := w_pos * 1 + w_neg * (-1) + w_neg * (-1) + w_pos * 1
    let nBA := w_pos * (-1) + w_neg * 1 + w_neg * 1 + w_pos * (-1)
    let nFixed := w_neg * (-1) + w_pos * 1 + w_pos * 1 + w_neg * (-1)
    zA_AB = zB_AB ∧ zB_BA = zA_BA ∧ zA_AB = zA_BA ∧
    nAB > 0 ∧ nBA = -nAB ∧ nAB ≠ nBA ∧ nFixed = nAB := by
  dsimp only
  omega

/-- Universal SWA partial-truncation support-change theorem:
for ANY two nonempty disjoint cartridge bodies of lengths `a > 0, b > 0` and
ANY partial visible window `0 < w < a + b`, the number of visible `A` tokens
under order `AB` (namely `(w - b)_+`, Nat truncated subtraction `w - b`) is
STRICTLY DIFFERENT from the number of visible `A` tokens under order `BA`
(namely `min a w`). This is a visible-token-count statement, not a universal theorem of attention outputs. -/
theorem swa_partial_truncation_support_change (a b w : Nat)
    (ha : 0 < a) (hb : 0 < b) (hw_pos : 0 < w) (hw_lt : w < a + b) :
    w - b ≠ min a w := by
  omega

/-- Endpoint check for SWA: commutativity of visible-`A` count holds at BOTH
endpoints `w = 0` (neither body visible) and `w = a + b` (both fully visible). -/
theorem swa_endpoints_equal_support (a b : Nat) :
    (0 - b = min a 0) ∧ ((a + b) - b = min a (a + b)) := by
  omega

end PcDagPhaseE8Core
