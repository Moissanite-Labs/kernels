/-
  Pure-Init Lean 4.36.0 Exact-Algebra Certificate for
  Zero-Inner-Loop-FWHT Dual-Projection Joint1b x 4/6 Decode GEMV.

  Proves over exact integers (Z) with zero external libraries, complete proofs,
  and axioms subset of {propext}:
    1. Exact symmetry of the 16x16 Walsh-Hadamard matrix: H_16^T = H_16
    2. Exact entrywise square-one property: H_16(i, j)^2 = 1
    3. Exact entrywise orthogonality: H_16^2 = 16 * I_16
    4. Exact equivalence of the 4-stage CUDA butterfly `fwht16` and direct matrix product `H_16 * v`
    5. Exact involution: fwht16 (fwht16 v) = 16 * v
    6. Exact self-adjointness: <fwht16 z, x> = <z, fwht16 x>
    7. Exact Parseval identity: <fwht16 v, fwht16 v> = 16 * <v, v>
    8. Exact DC concentration: fwht16 (mu * 1) = (16 * mu, 0, ..., 0)
    9. Exact single-block Dual-Projection Inner-Product Identity:
         <mu * 1 + H_16 z, x> = mu * (1^T x) + <z, H_16 x>
   10. Exact orthonormal-scaled (1/4 H_16 cleared by x4) gated block equivalence
   11. Exact arbitrary-length multi-block row equivalence (for any K = 16 * m and any gate mask)
   12. Exact integer bitwidth and DRAM compression ratios (256/89 vs BF16, 89/72 vs Plain NVFP4)
-/

namespace DualProjectionHadamard

/-- 16-element exact integer vector representing one NVFP4 micro-scaling block (b = 16). -/
structure Vec16 where
  v0  : Int
  v1  : Int
  v2  : Int
  v3  : Int
  v4  : Int
  v5  : Int
  v6  : Int
  v7  : Int
  v8  : Int
  v9  : Int
  v10 : Int
  v11 : Int
  v12 : Int
  v13 : Int
  v14 : Int
  v15 : Int
  deriving DecidableEq, Repr

/-- Constant-ones vector scaled by `mu`: mu * 1_16. -/
def constVec16 (mu : Int) : Vec16 :=
  ⟨mu, mu, mu, mu, mu, mu, mu, mu, mu, mu, mu, mu, mu, mu, mu, mu⟩

/-- Elementwise integer vector addition. -/
def addVec16 (a b : Vec16) : Vec16 :=
  ⟨a.v0 + b.v0,   a.v1 + b.v1,   a.v2 + b.v2,   a.v3 + b.v3,
   a.v4 + b.v4,   a.v5 + b.v5,   a.v6 + b.v6,   a.v7 + b.v7,
   a.v8 + b.v8,   a.v9 + b.v9,   a.v10 + b.v10, a.v11 + b.v11,
   a.v12 + b.v12, a.v13 + b.v13, a.v14 + b.v14, a.v15 + b.v15⟩

/-- Scalar multiplication on Vec16. -/
def scaleVec16 (c : Int) (a : Vec16) : Vec16 :=
  ⟨c * a.v0,  c * a.v1,  c * a.v2,  c * a.v3,
   c * a.v4,  c * a.v5,  c * a.v6,  c * a.v7,
   c * a.v8,  c * a.v9,  c * a.v10, c * a.v11,
   c * a.v12, c * a.v13, c * a.v14, c * a.v15⟩

/-- Sum of all 16 entries: 1^T x. -/
def sum16 (x : Vec16) : Int :=
  x.v0 + x.v1 + x.v2 + x.v3 + x.v4 + x.v5 + x.v6 + x.v7 +
  x.v8 + x.v9 + x.v10 + x.v11 + x.v12 + x.v13 + x.v14 + x.v15

/-- Exact integer inner product <a, b> = a^T b. -/
def dot16 (a b : Vec16) : Int :=
  a.v0 * b.v0 + a.v1 * b.v1 + a.v2 * b.v2 + a.v3 * b.v3 +
  a.v4 * b.v4 + a.v5 * b.v5 + a.v6 * b.v6 + a.v7 * b.v7 +
  a.v8 * b.v8 + a.v9 * b.v9 + a.v10 * b.v10 + a.v11 * b.v11 +
  a.v12 * b.v12 + a.v13 * b.v13 + a.v14 * b.v14 + a.v15 * b.v15

/-- 4-bit popcount parity modulo 2, used to define H_16(i, j) = (-1)^popcount(i & j). -/
def parity4 (n : Nat) : Nat :=
  ((n % 2) + ((n / 2) % 2) + ((n / 4) % 2) + ((n / 8) % 2)) % 2

/-- Entry (i, j) of the unnormalized 16x16 Sylvester Walsh-Hadamard matrix H_16. -/
def h16Entry (i j : Fin 16) : Int :=
  match parity4 (i.val &&& j.val) with
  | 0 => 1
  | _ => -1

/-- Explicit row-i entry of H_16 * v via direct 16-term matrix-vector summation. -/
def matVecH16Row (i : Fin 16) (v : Vec16) : Int :=
  h16Entry i ⟨0, by decide⟩ * v.v0 +
  h16Entry i ⟨1, by decide⟩ * v.v1 +
  h16Entry i ⟨2, by decide⟩ * v.v2 +
  h16Entry i ⟨3, by decide⟩ * v.v3 +
  h16Entry i ⟨4, by decide⟩ * v.v4 +
  h16Entry i ⟨5, by decide⟩ * v.v5 +
  h16Entry i ⟨6, by decide⟩ * v.v6 +
  h16Entry i ⟨7, by decide⟩ * v.v7 +
  h16Entry i ⟨8, by decide⟩ * v.v8 +
  h16Entry i ⟨9, by decide⟩ * v.v9 +
  h16Entry i ⟨10, by decide⟩ * v.v10 +
  h16Entry i ⟨11, by decide⟩ * v.v11 +
  h16Entry i ⟨12, by decide⟩ * v.v12 +
  h16Entry i ⟨13, by decide⟩ * v.v13 +
  h16Entry i ⟨14, by decide⟩ * v.v14 +
  h16Entry i ⟨15, by decide⟩ * v.v15

/-- Direct matrix-vector product H_16 * v. -/
def matVecH16 (v : Vec16) : Vec16 :=
  ⟨matVecH16Row ⟨0, by decide⟩ v,  matVecH16Row ⟨1, by decide⟩ v,
   matVecH16Row ⟨2, by decide⟩ v,  matVecH16Row ⟨3, by decide⟩ v,
   matVecH16Row ⟨4, by decide⟩ v,  matVecH16Row ⟨5, by decide⟩ v,
   matVecH16Row ⟨6, by decide⟩ v,  matVecH16Row ⟨7, by decide⟩ v,
   matVecH16Row ⟨8, by decide⟩ v,  matVecH16Row ⟨9, by decide⟩ v,
   matVecH16Row ⟨10, by decide⟩ v, matVecH16Row ⟨11, by decide⟩ v,
   matVecH16Row ⟨12, by decide⟩ v, matVecH16Row ⟨13, by decide⟩ v,
   matVecH16Row ⟨14, by decide⟩ v, matVecH16Row ⟨15, by decide⟩ v⟩

/-- Stage 1 (stride-1) Walsh-Hadamard butterfly. -/
def fwhtStage1 (v : Vec16) : Vec16 :=
  ⟨v.v0 + v.v1,   v.v0 - v.v1,   v.v2 + v.v3,   v.v2 - v.v3,
   v.v4 + v.v5,   v.v4 - v.v5,   v.v6 + v.v7,   v.v6 - v.v7,
   v.v8 + v.v9,   v.v8 - v.v9,   v.v10 + v.v11, v.v10 - v.v11,
   v.v12 + v.v13, v.v12 - v.v13, v.v14 + v.v15, v.v14 - v.v15⟩

/-- Stage 2 (stride-2) Walsh-Hadamard butterfly. -/
def fwhtStage2 (v : Vec16) : Vec16 :=
  ⟨v.v0 + v.v2,   v.v1 + v.v3,   v.v0 - v.v2,   v.v1 - v.v3,
   v.v4 + v.v6,   v.v5 + v.v7,   v.v4 - v.v6,   v.v5 - v.v7,
   v.v8 + v.v10,  v.v9 + v.v11,  v.v8 - v.v10,  v.v9 - v.v11,
   v.v12 + v.v14, v.v13 + v.v15, v.v12 - v.v14, v.v13 - v.v15⟩

/-- Stage 3 (stride-4) Walsh-Hadamard butterfly. -/
def fwhtStage3 (v : Vec16) : Vec16 :=
  ⟨v.v0 + v.v4,  v.v1 + v.v5,  v.v2 + v.v6,  v.v3 + v.v7,
   v.v0 - v.v4,  v.v1 - v.v5,  v.v2 - v.v6,  v.v3 - v.v7,
   v.v8 + v.v12, v.v9 + v.v13, v.v10 + v.v14, v.v11 + v.v15,
   v.v8 - v.v12, v.v9 - v.v13, v.v10 - v.v14, v.v11 - v.v15⟩

/-- Stage 4 (stride-8) Walsh-Hadamard butterfly. -/
def fwhtStage4 (v : Vec16) : Vec16 :=
  ⟨v.v0 + v.v8,  v.v1 + v.v9,  v.v2 + v.v10, v.v3 + v.v11,
   v.v4 + v.v12, v.v5 + v.v13, v.v6 + v.v14, v.v7 + v.v15,
   v.v0 - v.v8,  v.v1 - v.v9,  v.v2 - v.v10, v.v3 - v.v11,
   v.v4 - v.v12, v.v5 - v.v13, v.v6 - v.v14, v.v7 - v.v15⟩

/-- Exact 4-stage Fast Walsh-Hadamard Transform matching the CUDA pre-transform kernel. -/
def fwht16 (v : Vec16) : Vec16 :=
  fwhtStage4 (fwhtStage3 (fwhtStage2 (fwhtStage1 v)))

/-- Exact (i, k) entry of the matrix product H_16 * H_16. -/
def h16GramEntry (i k : Fin 16) : Int :=
  h16Entry i ⟨0, by decide⟩ * h16Entry ⟨0, by decide⟩ k +
  h16Entry i ⟨1, by decide⟩ * h16Entry ⟨1, by decide⟩ k +
  h16Entry i ⟨2, by decide⟩ * h16Entry ⟨2, by decide⟩ k +
  h16Entry i ⟨3, by decide⟩ * h16Entry ⟨3, by decide⟩ k +
  h16Entry i ⟨4, by decide⟩ * h16Entry ⟨4, by decide⟩ k +
  h16Entry i ⟨5, by decide⟩ * h16Entry ⟨5, by decide⟩ k +
  h16Entry i ⟨6, by decide⟩ * h16Entry ⟨6, by decide⟩ k +
  h16Entry i ⟨7, by decide⟩ * h16Entry ⟨7, by decide⟩ k +
  h16Entry i ⟨8, by decide⟩ * h16Entry ⟨8, by decide⟩ k +
  h16Entry i ⟨9, by decide⟩ * h16Entry ⟨9, by decide⟩ k +
  h16Entry i ⟨10, by decide⟩ * h16Entry ⟨10, by decide⟩ k +
  h16Entry i ⟨11, by decide⟩ * h16Entry ⟨11, by decide⟩ k +
  h16Entry i ⟨12, by decide⟩ * h16Entry ⟨12, by decide⟩ k +
  h16Entry i ⟨13, by decide⟩ * h16Entry ⟨13, by decide⟩ k +
  h16Entry i ⟨14, by decide⟩ * h16Entry ⟨14, by decide⟩ k +
  h16Entry i ⟨15, by decide⟩ * h16Entry ⟨15, by decide⟩ k

-- Pure-Init axiom-free integer algebra helpers (zero omega / Quot.sound / Classical.choice)

private theorem int_add_sub_two (a b : Int) : (a + b) + (a - b) = 2 * a := by
  rw [Int.sub_eq_add_neg, Int.two_mul]
  have h : a + b + (a + -b) = a + a + (b + -b) := by ac_rfl
  rw [h, Int.add_right_neg, Int.add_zero]

private theorem int_sub_sub_two (a b : Int) : (a + b) - (a - b) = 2 * b := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg, Int.two_mul]
  have h : a + b + (-a + b) = b + b + (a + -a) := by ac_rfl
  rw [h, Int.add_right_neg, Int.add_zero]

/-- Theorem 1: Exact matrix symmetry H_16^T = H_16. -/
theorem h16Entry_symm : ∀ i j : Fin 16, h16Entry i j = h16Entry j i := by
  decide

/-- Theorem 2: Every entry of H_16 has square 1. -/
theorem h16Entry_sq_one : ∀ i j : Fin 16, h16Entry i j * h16Entry i j = 1 := by
  decide

/-- Theorem 3: Exact matrix involution H_16^2 = 16 * I_16 across all 256 entry pairs. -/
theorem h16_gram_eq_16_id :
    ∀ i k : Fin 16, h16GramEntry i k = if i = k then 16 else 0 := by
  decide

/-- Standard basis vector e_k in Z^16. -/
def basisVec16 (k : Fin 16) : Vec16 :=
  match k.val with
  | 0  => ⟨1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 1  => ⟨0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 2  => ⟨0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 3  => ⟨0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 4  => ⟨0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 5  => ⟨0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 6  => ⟨0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 7  => ⟨0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 8  => ⟨0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0⟩
  | 9  => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0⟩
  | 10 => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0⟩
  | 11 => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0⟩
  | 12 => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0⟩
  | 13 => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0⟩
  | 14 => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0⟩
  | _  => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1⟩

/-- Linearity helpers for `fwht16` and `matVecH16` (pure-Init, zero axioms). -/
private theorem stage1_add (a b : Vec16) :
    fwhtStage1 (addVec16 a b) = addVec16 (fwhtStage1 a) (fwhtStage1 b) := by
  rcases a with ⟨a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
  rcases b with ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩
  simp only [fwhtStage1, addVec16]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add]); ac_rfl)

private theorem stage2_add (a b : Vec16) :
    fwhtStage2 (addVec16 a b) = addVec16 (fwhtStage2 a) (fwhtStage2 b) := by
  rcases a with ⟨a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
  rcases b with ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩
  simp only [fwhtStage2, addVec16]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add]); ac_rfl)

private theorem stage3_add (a b : Vec16) :
    fwhtStage3 (addVec16 a b) = addVec16 (fwhtStage3 a) (fwhtStage3 b) := by
  rcases a with ⟨a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
  rcases b with ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩
  simp only [fwhtStage3, addVec16]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add]); ac_rfl)

private theorem stage4_add (a b : Vec16) :
    fwhtStage4 (addVec16 a b) = addVec16 (fwhtStage4 a) (fwhtStage4 b) := by
  rcases a with ⟨a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
  rcases b with ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩
  simp only [fwhtStage4, addVec16]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add]); ac_rfl)

private theorem stage4_scale (c : Int) (v : Vec16) :
    fwhtStage4 (scaleVec16 c v) = scaleVec16 c (fwhtStage4 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage4, scaleVec16, Int.mul_add, Int.mul_sub]

private theorem fwht16_add (a b : Vec16) :
    fwht16 (addVec16 a b) = addVec16 (fwht16 a) (fwht16 b) := by
  unfold fwht16
  rw [stage1_add, stage2_add, stage3_add, stage4_add]

private theorem matVecH16Row_add (i : Fin 16) (a b : Vec16) :
    matVecH16Row i (addVec16 a b) = matVecH16Row i a + matVecH16Row i b := by
  rcases a with ⟨a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
  rcases b with ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩
  simp only [matVecH16Row, addVec16, Int.mul_add]
  ac_rfl

private theorem matVecH16_add (a b : Vec16) :
    matVecH16 (addVec16 a b) = addVec16 (matVecH16 a) (matVecH16 b) := by
  simp only [matVecH16, matVecH16Row_add]
  rfl

private theorem matVecH16Row_scale (i : Fin 16) (c : Int) (v : Vec16) :
    matVecH16Row i (scaleVec16 c v) = c * matVecH16Row i v := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [matVecH16Row, scaleVec16, Int.mul_add]
  have h : ∀ s x : Int, s * (c * x) = c * (s * x) := fun s x => by ac_rfl
  simp only [h]

private theorem matVecH16_scale (c : Int) (v : Vec16) :
    matVecH16 (scaleVec16 c v) = scaleVec16 c (matVecH16 v) := by
  simp only [matVecH16, matVecH16Row_scale]
  rfl

/-- Basis verification: `fwht16` matches `matVecH16` on all 16 standard basis vectors. -/
theorem fwht16_eq_matVecH16_basis :
    ∀ k : Fin 16, fwht16 (basisVec16 k) = matVecH16 (basisVec16 k) := by
  decide

/-- Basis decomposition of any vector in Z^16. -/
private theorem vec16_basis_decomp (v : Vec16) :
    v = addVec16 (scaleVec16 v.v0  (basisVec16 ⟨0, by decide⟩))
       (addVec16 (scaleVec16 v.v1  (basisVec16 ⟨1, by decide⟩))
       (addVec16 (scaleVec16 v.v2  (basisVec16 ⟨2, by decide⟩))
       (addVec16 (scaleVec16 v.v3  (basisVec16 ⟨3, by decide⟩))
       (addVec16 (scaleVec16 v.v4  (basisVec16 ⟨4, by decide⟩))
       (addVec16 (scaleVec16 v.v5  (basisVec16 ⟨5, by decide⟩))
       (addVec16 (scaleVec16 v.v6  (basisVec16 ⟨6, by decide⟩))
       (addVec16 (scaleVec16 v.v7  (basisVec16 ⟨7, by decide⟩))
       (addVec16 (scaleVec16 v.v8  (basisVec16 ⟨8, by decide⟩))
       (addVec16 (scaleVec16 v.v9  (basisVec16 ⟨9, by decide⟩))
       (addVec16 (scaleVec16 v.v10 (basisVec16 ⟨10, by decide⟩))
       (addVec16 (scaleVec16 v.v11 (basisVec16 ⟨11, by decide⟩))
       (addVec16 (scaleVec16 v.v12 (basisVec16 ⟨12, by decide⟩))
       (addVec16 (scaleVec16 v.v13 (basisVec16 ⟨13, by decide⟩))
       (addVec16 (scaleVec16 v.v14 (basisVec16 ⟨14, by decide⟩))
                 (scaleVec16 v.v15 (basisVec16 ⟨15, by decide⟩)))))))))))))))) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [basisVec16, scaleVec16, addVec16, Int.mul_one, Int.mul_zero, Int.add_zero, Int.zero_add]

-- Stage involution helpers: each butterfly stage squares to `2 * I`.

private theorem fwhtStage1_inv (v : Vec16) : fwhtStage1 (fwhtStage1 v) = scaleVec16 2 v := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage1, scaleVec16, int_add_sub_two, int_sub_sub_two]

private theorem fwhtStage2_inv (v : Vec16) : fwhtStage2 (fwhtStage2 v) = scaleVec16 2 v := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage2, scaleVec16, int_add_sub_two, int_sub_sub_two]

private theorem fwhtStage3_inv (v : Vec16) : fwhtStage3 (fwhtStage3 v) = scaleVec16 2 v := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage3, scaleVec16, int_add_sub_two, int_sub_sub_two]

private theorem fwhtStage4_inv (v : Vec16) : fwhtStage4 (fwhtStage4 v) = scaleVec16 2 v := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage4, scaleVec16, int_add_sub_two, int_sub_sub_two]

-- Pairwise commutation of the 4 butterfly stages (Kronecker tensor factors commute).

private theorem stage1_stage2_comm (v : Vec16) :
    fwhtStage1 (fwhtStage2 v) = fwhtStage2 (fwhtStage1 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage1, fwhtStage2]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]); ac_rfl)

private theorem stage1_stage3_comm (v : Vec16) :
    fwhtStage1 (fwhtStage3 v) = fwhtStage3 (fwhtStage1 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage1, fwhtStage3]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]); ac_rfl)

private theorem stage1_stage4_comm (v : Vec16) :
    fwhtStage1 (fwhtStage4 v) = fwhtStage4 (fwhtStage1 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage1, fwhtStage4]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]); ac_rfl)

private theorem stage2_stage3_comm (v : Vec16) :
    fwhtStage2 (fwhtStage3 v) = fwhtStage3 (fwhtStage2 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage2, fwhtStage3]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]); ac_rfl)

private theorem stage2_stage4_comm (v : Vec16) :
    fwhtStage2 (fwhtStage4 v) = fwhtStage4 (fwhtStage2 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage2, fwhtStage4]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]); ac_rfl)

private theorem stage3_stage4_comm (v : Vec16) :
    fwhtStage3 (fwhtStage4 v) = fwhtStage4 (fwhtStage3 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage3, fwhtStage4]
  congr 1 <;> ((try simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]); ac_rfl)

-- Linearity of butterfly stages under scalar multiplication.

private theorem stage1_scale (c : Int) (v : Vec16) :
    fwhtStage1 (scaleVec16 c v) = scaleVec16 c (fwhtStage1 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage1, scaleVec16, Int.mul_add, Int.mul_sub]

private theorem stage2_scale (c : Int) (v : Vec16) :
    fwhtStage2 (scaleVec16 c v) = scaleVec16 c (fwhtStage2 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage2, scaleVec16, Int.mul_add, Int.mul_sub]

private theorem stage3_scale (c : Int) (v : Vec16) :
    fwhtStage3 (scaleVec16 c v) = scaleVec16 c (fwhtStage3 v) := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [fwhtStage3, scaleVec16, Int.mul_add, Int.mul_sub]

private theorem fwht16_scale (c : Int) (v : Vec16) :
    fwht16 (scaleVec16 c v) = scaleVec16 c (fwht16 v) := by
  unfold fwht16
  rw [stage1_scale, stage2_scale, stage3_scale, stage4_scale]

/-- Theorem 4: The 4-stage CUDA butterfly `fwht16` equals direct matrix-vector product `H_16 * v`
    for all v in Z^16 (by linearity + exact agreement on all 16 basis vectors). -/
theorem fwht16_eq_matVecH16 (v : Vec16) : fwht16 v = matVecH16 v := by
  conv => lhs; rw [vec16_basis_decomp v]
  conv => rhs; rw [vec16_basis_decomp v]
  simp only [fwht16_add, fwht16_scale, matVecH16_add, matVecH16_scale, fwht16_eq_matVecH16_basis]

private theorem scaleVec16_comp (a b : Int) (v : Vec16) :
    scaleVec16 a (scaleVec16 b v) = scaleVec16 (a * b) v := by
  rcases v with ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩
  simp only [scaleVec16, Int.mul_assoc]

/-- Reverse order of the 4 butterfly stages equals forward order. -/
private theorem fwht_reverse_eq_forward (v : Vec16) :
    fwhtStage1 (fwhtStage2 (fwhtStage3 (fwhtStage4 v))) =
    fwhtStage4 (fwhtStage3 (fwhtStage2 (fwhtStage1 v))) := by
  rw [stage1_stage2_comm, stage1_stage3_comm, stage1_stage4_comm]
  rw [stage2_stage3_comm, stage2_stage4_comm]
  rw [stage3_stage4_comm]

/-- Theorem 5: Exact vector involution H_16 (H_16 v) = 16 * v. -/
theorem fwht16_involution (v : Vec16) : fwht16 (fwht16 v) = scaleVec16 16 v := by
  unfold fwht16
  rw [← fwht_reverse_eq_forward (fwhtStage4 (fwhtStage3 (fwhtStage2 (fwhtStage1 v))))]
  rw [fwhtStage4_inv, stage3_scale, fwhtStage3_inv, stage2_scale, stage2_scale,
      fwhtStage2_inv, stage1_scale, stage1_scale, stage1_scale, fwhtStage1_inv,
      scaleVec16_comp, scaleVec16_comp, scaleVec16_comp]
  rfl

/-- Stage-1 butterfly is self-adjoint under `dot16`. -/
theorem fwhtStage1_adjoint (z x : Vec16) :
    dot16 (fwhtStage1 z) x = dot16 z (fwhtStage1 x) := by
  rcases z with ⟨z0, z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15⟩
  rcases x with ⟨x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15⟩
  simp only [dot16, fwhtStage1, Int.sub_eq_add_neg, Int.add_mul, Int.mul_add,
             Int.neg_mul, Int.mul_neg]
  ac_rfl

/-- Stage-2 butterfly is self-adjoint under `dot16`. -/
theorem fwhtStage2_adjoint (z x : Vec16) :
    dot16 (fwhtStage2 z) x = dot16 z (fwhtStage2 x) := by
  rcases z with ⟨z0, z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15⟩
  rcases x with ⟨x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15⟩
  simp only [dot16, fwhtStage2, Int.sub_eq_add_neg, Int.add_mul, Int.mul_add,
             Int.neg_mul, Int.mul_neg]
  ac_rfl

/-- Stage-3 butterfly is self-adjoint under `dot16`. -/
theorem fwhtStage3_adjoint (z x : Vec16) :
    dot16 (fwhtStage3 z) x = dot16 z (fwhtStage3 x) := by
  rcases z with ⟨z0, z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15⟩
  rcases x with ⟨x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15⟩
  simp only [dot16, fwhtStage3, Int.sub_eq_add_neg, Int.add_mul, Int.mul_add,
             Int.neg_mul, Int.mul_neg]
  ac_rfl

/-- Stage-4 butterfly is self-adjoint under `dot16`. -/
theorem fwhtStage4_adjoint (z x : Vec16) :
    dot16 (fwhtStage4 z) x = dot16 z (fwhtStage4 x) := by
  rcases z with ⟨z0, z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15⟩
  rcases x with ⟨x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15⟩
  simp only [dot16, fwhtStage4, Int.sub_eq_add_neg, Int.add_mul, Int.mul_add,
             Int.neg_mul, Int.mul_neg]
  ac_rfl

/-- Theorem 6: Exact self-adjointness <H_16 z, x> = <z, H_16 x> for all z, x in Z^16. -/
theorem fwht16_adjoint_dot (z x : Vec16) :
    dot16 (fwht16 z) x = dot16 z (fwht16 x) := by
  unfold fwht16
  rw [fwhtStage4_adjoint, fwhtStage3_adjoint, fwhtStage2_adjoint, fwhtStage1_adjoint,
      fwht_reverse_eq_forward]

/-- Bilinearity helper for `dot16 (scaleVec16 c a) b = c * dot16 a b`. -/
theorem dot16_scale_left (c : Int) (a b : Vec16) :
    dot16 (scaleVec16 c a) b = c * dot16 a b := by
  rcases a with ⟨a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
  rcases b with ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩
  simp only [dot16, scaleVec16, Int.mul_assoc, Int.mul_add]

/-- Theorem 7: Exact Parseval identity <H_16 v, H_16 v> = 16 * <v, v>. -/
theorem fwht16_parseval (v : Vec16) :
    dot16 (fwht16 v) (fwht16 v) = 16 * dot16 v v := by
  rw [← fwht16_adjoint_dot, fwht16_involution, dot16_scale_left]

/-- Theorem 8: Exact DC concentration: H_16 (mu * 1) = (16 * mu, 0, ..., 0). -/
theorem fwht16_const_one (mu : Int) :
    fwht16 (constVec16 mu) = ⟨16 * mu, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ := by
  have h16 : (((mu + mu) + (mu + mu)) + ((mu + mu) + (mu + mu))) +
             (((mu + mu) + (mu + mu)) + ((mu + mu) + (mu + mu))) = 16 * mu := by
    simp only [← Int.two_mul, ← Int.mul_assoc]
    rfl
  simp only [fwht16, fwhtStage1, fwhtStage2, fwhtStage3, fwhtStage4, constVec16,
             Int.sub_self, Int.add_zero, h16]

/-- Linearity of `dot16` in the left argument. -/
theorem dot16_add_left (a b x : Vec16) :
    dot16 (addVec16 a b) x = dot16 a x + dot16 b x := by
  rcases a with ⟨a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
  rcases b with ⟨b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15⟩
  rcases x with ⟨x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15⟩
  simp only [dot16, addVec16, Int.add_mul]
  ac_rfl

/-- Constant-vector dot product `<mu * 1, x> = mu * sum16 x`. -/
theorem dot16_const_left (mu : Int) (x : Vec16) :
    dot16 (constVec16 mu) x = mu * sum16 x := by
  rcases x with ⟨x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15⟩
  simp only [dot16, constVec16, sum16, Int.mul_add]

/-- Theorem 9: Exact Dual-Projection Inner-Product Identity (unnormalized H_16):
      (mu * 1 + H_16 z)^T x = mu * (1^T x) + z^T (H_16 x). -/
theorem dual_projection_block_identity (mu : Int) (z x : Vec16) :
    dot16 (addVec16 (constVec16 mu) (fwht16 z)) x =
      mu * sum16 x + dot16 z (fwht16 x) := by
  rw [dot16_add_left, dot16_const_left, fwht16_adjoint_dot]

/-- A single quantized Joint1b x 4/6 weight block with 1-bit gate, integer mean `mu`, and code `z`.
    Under orthonormal scaling (1/4 H_16), clearing the factor of 4 into exact integers gives:
      gate = false: w_deq = 4 * z
      gate = true : w_deq = 4 * mu * 1 + H_16 * z. -/
structure GatedBlock where
  gate : Bool
  mu   : Int
  z    : Vec16
  deriving DecidableEq, Repr

/-- Explicit weight-space dequantization of one Joint1b x 4/6 block (scaled by 4 in Z). -/
def dequantWeightBlock4 (blk : GatedBlock) : Vec16 :=
  if blk.gate then
    addVec16 (constVec16 (4 * blk.mu)) (fwht16 blk.z)
  else
    scaleVec16 4 blk.z

/-- Pre-transformed activation block `(x_raw, x_fwht, x_sum)` computed ONCE per activation vector. -/
structure PretransformedXBlock where
  xRaw  : Vec16
  xFwht : Vec16
  xSum  : Int
  deriving DecidableEq, Repr

/-- O(K) activation pre-transform operator matching `k_pretransform_x_dual`. -/
def pretransformXBlock (x : Vec16) : PretransformedXBlock :=
  ⟨x, fwht16 x, sum16 x⟩

/-- Zero-inner-loop-FWHT Dual-Projection block dot product matching `accum_block16_dualproj`. -/
def dualProjBlockDot4 (blk : GatedBlock) (px : PretransformedXBlock) : Int :=
  if blk.gate then
    4 * blk.mu * px.xSum + dot16 blk.z px.xFwht
  else
    4 * dot16 blk.z px.xRaw

/-- Theorem 10: Exact single-block equivalence between explicit weight-space dequantization
    and the zero-inner-loop-FWHT dual-projection kernel (both gate=false and gate=true). -/
theorem gated_block_dual_projection_equiv (blk : GatedBlock) (x : Vec16) :
    dot16 (dequantWeightBlock4 blk) x = dualProjBlockDot4 blk (pretransformXBlock x) := by
  cases hg : blk.gate
  · simp only [dequantWeightBlock4, dualProjBlockDot4, pretransformXBlock, hg]
    exact dot16_scale_left 4 blk.z x
  · simp only [dequantWeightBlock4, dualProjBlockDot4, pretransformXBlock, hg]
    exact dual_projection_block_identity (4 * blk.mu) blk.z x

/-- Full row dot product by explicit per-block weight dequantization over any K = 16 * m blocks. -/
def rowExplicitDequantDot4 : List (GatedBlock × Vec16) → Int
  | [] => 0
  | (blk, x) :: rest => dot16 (dequantWeightBlock4 blk) x + rowExplicitDequantDot4 rest

/-- Full row dot product by zero-inner-loop-FWHT dual projection over pre-transformed activations. -/
def rowDualProjDot4 : List (GatedBlock × Vec16) → Int
  | [] => 0
  | (blk, x) :: rest => dualProjBlockDot4 blk (pretransformXBlock x) + rowDualProjDot4 rest

/-- Theorem 11: Arbitrary-length multi-block row equivalence for ANY hidden dimension K = 16 * m
    and ANY per-block gate bitmask (structural induction over the block list). -/
theorem multi_block_row_dual_projection_equiv (pairs : List (GatedBlock × Vec16)) :
    rowExplicitDequantDot4 pairs = rowDualProjDot4 pairs := by
  induction pairs with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨blk, x⟩
    simp only [rowExplicitDequantDot4, rowDualProjDot4]
    rw [gated_block_dual_projection_equiv blk x, ih]

/-- Theorem 12: Exact integer bit-accounting per 16-weight block and exact rational
    compression/bandwidth bounds:
      BF16          = 256 bits / 16 weights = 16.0000 bpw
      Plain / 4/6   =  72 bits / 16 weights =  4.5000 bpw
      Joint1b x 4/6 =  89 bits / 16 weights =  5.5625 bpw (64 q + 8 scale + 16 mu + 1 gate)
    Exact compression over BF16: 256 / 89 > 2.876x (strictly > 2.87x).
    Exact DRAM ratio vs Plain NVFP4: 89 / 72 < 1.2362x (strictly < 1.30x). -/
theorem joint1b46_bitwidth_and_compression_exact :
    let bits_bf16 : Nat := 16 * 16
    let bits_plain_nvfp4 : Nat := 16 * 4 + 8
    let bits_joint1b46 : Nat := 16 * 4 + 8 + 16 + 1
    bits_bf16 = 256 ∧
    bits_plain_nvfp4 = 72 ∧
    bits_joint1b46 = 89 ∧
    bits_bf16 * 100 > bits_joint1b46 * 287 ∧
    bits_joint1b46 * 10000 < bits_plain_nvfp4 * 12362 ∧
    bits_joint1b46 * 100 < bits_plain_nvfp4 * 130 := by
  decide

end DualProjectionHadamard
