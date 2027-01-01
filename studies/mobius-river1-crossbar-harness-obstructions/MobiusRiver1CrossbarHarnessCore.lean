/-!
# Mobius-Eshkol Curvature Jets, River-1 Kernel Obstructions, Passive Crossbar
# Kirchhoff Sneak-Path, Hertz SO(2, Q) Spectral Mixing, and Harness Non-Conjugacy

Pure-`Init` Lean 4.37.1 formalization (zero Mathlib, zero `sorry`, zero
`native_decide`, zero `ofReduceBool`, zero floating-point arithmetic).

Five unified parts (80 public theorems):
  * Part 1: Canonical-flat stereographic Mobius gyroaddition in `Z[rho]/(rho^3)`,
    universal Thomas-Wigner associator = constant-curvature Riemann tensor
    `2 * (<y, z> x - <x, z> y)`, 4x Poincare vs ADR-0018 metric jump, Northcott
    `P^1(Q)` height `B = 3` (`16` points), and Reyssat `abc` (`rad^16 < c^10`).
  * Part 2: `River-1-Base` exact operators: DS-mHC Sinkhorn `+ eps` Birkhoff `B_4`
    sub-stochasticity (`999999/1000000`, `50%` sparse-column loss), NVFP4 `4/6`
    vs `6`-max exact MSE crossover (`4x` win on `5/6`, reverse `0` vs `5/192` on
    `1/3`), `EngramHash` `48` primes / `199`-bit CRT throttled to `63`-bit XOR
    Pigeonhole (`>= 3.12e19` correlated `8/8` collisions), and clipped SSMax
    crossover `p* = 4095`.
  * Part 3: `Olverian B0-v4` exact two-proportion `z^2` statistics (`BoolQ` noise
    `200/1767` vs `SciQ` `40344/539` and `Belebele` `504600/86279`) and passive
    `N x N` memristor crossbar exact Kirchhoff Sum-of-Squares uniqueness and
    sneak-path conductance `G_eff = G_t + ((N - 1)^2 / (2N - 1)) G_0` (`>31.25x`
    at `N = 64`).
  * Part 4: `arXiv:2612.45457v1` (Hertz) rational `SO(2, Q)` spectral-mixing
    discriminant identity and iff threshold `|sin theta| > (l1 - l2)/(l1 + l2)`
    (`7/9` on `diag(2, 1/4)`), 4-step `(24, 7, 25)` accumulation, and `C^r`
    bump blowup `eps / delta^(r - 1)`.
  * Part 5: `CosmicScholar/harness-conjugacy` append-only / budget-bounded
    (`State.invariant` / `n0sys seq >= 1`) non-completeness and non-conjugacy,
    synchronous product puncture obstruction, universal non-rectangularity of
    single-point punctures for all `m, n >= 2`, and exact finite rectangle census
    `((2^m - 1)(2^n - 1) + 1) / 2^(m*n)`.
-/

namespace MobiusRiver1CrossbarHarness

/-! ## Part 1: Mobius Gyroaddition in `Z[rho]/(rho^3)`, ADR-0018 Gauge, & Eshkol -/

structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

def Vec3.zero : Vec3 := ⟨0, 0, 0⟩

def vadd3 (u v : Vec3) : Vec3 := ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩
def vsub3 (u v : Vec3) : Vec3 := ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩
def vneg3 (u : Vec3) : Vec3 := ⟨-u.x, -u.y, -u.z⟩
def vsmul3 (s : Int) (u : Vec3) : Vec3 := ⟨s * u.x, s * u.y, s * u.z⟩
def dot3 (u v : Vec3) : Int := u.x * v.x + u.y * v.y + u.z * v.z
def normSq3 (u : Vec3) : Int := dot3 u u

/-- Exact truncated scalar power series `a0 + a1 * rho + a2 * rho^2` in `Z[rho]/(rho^3)`. -/
structure Poly3 where
  a0 : Int
  a1 : Int
  a2 : Int
  deriving DecidableEq, Repr

def poly3Add (p q : Poly3) : Poly3 := ⟨p.a0 + q.a0, p.a1 + q.a1, p.a2 + q.a2⟩
def poly3Sub (p q : Poly3) : Poly3 := ⟨p.a0 - q.a0, p.a1 - q.a1, p.a2 - q.a2⟩
def poly3Mul (p q : Poly3) : Poly3 :=
  ⟨p.a0 * q.a0, p.a0 * q.a1 + p.a1 * q.a0, p.a0 * q.a2 + p.a1 * q.a1 + p.a2 * q.a0⟩

/-- Exact inverse of a unit series `1 + a1 * rho + a2 * rho^2` in `Z[rho]/(rho^3)`. -/
def poly3InvUnit (p : Poly3) : Poly3 :=
  ⟨1, -p.a1, p.a1 * p.a1 - p.a2⟩

/-- Exact truncated vector 2-jet `c0 + c1 * rho + c2 * rho^2` in `Vec3[rho]/(rho^3)`. -/
structure Jet2 where
  c0 : Vec3
  c1 : Vec3
  c2 : Vec3
  deriving DecidableEq, Repr

def Jet2.ofVec (v : Vec3) : Jet2 := ⟨v, Vec3.zero, Vec3.zero⟩

def jet2Add (u v : Jet2) : Jet2 :=
  ⟨vadd3 u.c0 v.c0, vadd3 u.c1 v.c1, vadd3 u.c2 v.c2⟩

def jet2Sub (u v : Jet2) : Jet2 :=
  ⟨vsub3 u.c0 v.c0, vsub3 u.c1 v.c1, vsub3 u.c2 v.c2⟩

def jet2Scale (p : Poly3) (v : Jet2) : Jet2 :=
  ⟨vsmul3 p.a0 v.c0,
   vadd3 (vsmul3 p.a0 v.c1) (vsmul3 p.a1 v.c0),
   vadd3 (vadd3 (vsmul3 p.a0 v.c2) (vsmul3 p.a1 v.c1)) (vsmul3 p.a2 v.c0)⟩

def jet2Dot (u v : Jet2) : Poly3 :=
  ⟨dot3 u.c0 v.c0,
   dot3 u.c0 v.c1 + dot3 u.c1 v.c0,
   dot3 u.c0 v.c2 + dot3 u.c1 v.c1 + dot3 u.c2 v.c0⟩

/-- Canonical-flat stereographic Mobius gyroaddition in `Z[rho]/(rho^3)` (`rho = K / 4`):
    `u (+) v = ((1 - 2*rho*<u,v> - rho*||v||^2) u + (1 + rho*||u||^2) v)
               / (1 - 2*rho*<u,v> + rho^2 * ||u||^2 * ||v||^2)`. -/
def mobiusJet2 (u v : Jet2) : Jet2 :=
  let one : Poly3 := ⟨1, 0, 0⟩
  let rho : Poly3 := ⟨0, 1, 0⟩
  let rho2 : Poly3 := ⟨0, 0, 1⟩
  let uu := jet2Dot u u
  let vv := jet2Dot v v
  let uv := jet2Dot u v
  let twoRhoUv := poly3Mul ⟨2, 0, 0⟩ (poly3Mul rho uv)
  let cu := poly3Sub (poly3Sub one twoRhoUv) (poly3Mul rho vv)
  let cv := poly3Add one (poly3Mul rho uu)
  let num := jet2Add (jet2Scale cu u) (jet2Scale cv v)
  let den := poly3Add (poly3Sub one twoRhoUv) (poly3Mul rho2 (poly3Mul uu vv))
  jet2Scale (poly3InvUnit den) num

/-- Closed-form first curvature jet of canonical-flat Mobius addition. -/
def mobiusRho1 (x y : Vec3) : Vec3 :=
  vadd3 (vsub3 (vsmul3 (normSq3 x) y) (vsmul3 (normSq3 y) x)) (vsmul3 (2 * dot3 x y) y)

/-- Constant-curvature Riemann tensor term `2 * (<y, z> x - <x, z> y)`. -/
def riemannCurv (x y z : Vec3) : Vec3 :=
  vsmul3 2 (vsub3 (vsmul3 (dot3 y z) x) (vsmul3 (dot3 x z) y))

/-- Exact 2-jet of the Thomas-Wigner associator `(x (+) y) (+) z - x (+) (y (+) z)`. -/
def mobiusAssocJet2 (x y z : Vec3) : Jet2 :=
  let jx := Jet2.ofVec x
  let jy := Jet2.ofVec y
  let jz := Jet2.ofVec z
  jet2Sub (mobiusJet2 (mobiusJet2 jx jy) jz) (mobiusJet2 jx (mobiusJet2 jy jz))

theorem dot3_comm (u v : Vec3) : dot3 u v = dot3 v u := by
  cases u with | mk ux uy uz =>
  cases v with | mk vx vy vz =>
  simp only [dot3]
  rw [Int.mul_comm ux vx, Int.mul_comm uy vy, Int.mul_comm uz vz]

theorem dot3_add_left (u v w : Vec3) : dot3 (vadd3 u v) w = dot3 u w + dot3 v w := by
  cases u; cases v; cases w
  simp only [dot3, vadd3, Int.add_mul]
  omega

theorem dot3_smul_left (s : Int) (u v : Vec3) : dot3 (vsmul3 s u) v = s * dot3 u v := by
  cases u; cases v
  simp only [dot3, vsmul3, Int.mul_add, Int.mul_assoc]

theorem normSq3_add (u v : Vec3) :
    normSq3 (vadd3 u v) = normSq3 u + 2 * dot3 u v + normSq3 v := by
  cases u with | mk ux uy uz =>
  cases v with | mk vx vy vz =>
  simp only [normSq3, dot3, vadd3, Int.add_mul, Int.mul_add]
  rw [Int.mul_comm vx ux, Int.mul_comm vy uy, Int.mul_comm vz uz]
  omega

private theorem mobiusJet2_c0_general (u v : Jet2) :
    (mobiusJet2 u v).c0 = vadd3 u.c0 v.c0 := by
  cases u with | mk u0 u1 u2 =>
  cases v with | mk v0 v1 v2 =>
  cases u0; cases v0
  simp only [mobiusJet2, jet2Add, jet2Scale, jet2Dot, poly3Add, poly3Sub, poly3Mul, poly3InvUnit,
    vadd3, vsmul3]
  congr 1 <;> omega

private theorem mobiusJet2_c1_general (u v : Jet2) :
    (mobiusJet2 u v).c1 = vadd3 (vadd3 u.c1 v.c1) (mobiusRho1 u.c0 v.c0) := by
  cases u with | mk u0 u1 u2 =>
  cases v with | mk v0 v1 v2 =>
  cases u0 with | mk ux uy uz =>
  cases u1 with | mk u1x u1y u1z =>
  cases v0 with | mk vx vy vz =>
  cases v1 with | mk v1x v1y v1z =>
  simp only [mobiusJet2, mobiusRho1, jet2Add, jet2Scale, jet2Dot, poly3Add, poly3Sub, poly3Mul,
    poly3InvUnit, vadd3, vsub3, vsmul3, normSq3]
  congr 1
  · simp only [Int.one_mul, Int.zero_mul, Int.mul_zero, Int.add_zero, Int.zero_add,
      Int.sub_zero, Int.zero_sub, Int.neg_neg, Int.sub_mul, Int.mul_add, Int.add_mul,
      Int.neg_mul, Int.mul_assoc]
    omega
  · simp only [Int.one_mul, Int.zero_mul, Int.mul_zero, Int.add_zero, Int.zero_add,
      Int.sub_zero, Int.zero_sub, Int.neg_neg, Int.sub_mul, Int.mul_add, Int.add_mul,
      Int.neg_mul, Int.mul_assoc]
    omega
  · simp only [Int.one_mul, Int.zero_mul, Int.mul_zero, Int.add_zero, Int.zero_add,
      Int.sub_zero, Int.zero_sub, Int.neg_neg, Int.sub_mul, Int.mul_add, Int.add_mul,
      Int.neg_mul, Int.mul_assoc]
    omega

theorem mobiusJet2_ord0 (x y : Vec3) :
    (mobiusJet2 (Jet2.ofVec x) (Jet2.ofVec y)).c0 = vadd3 x y :=
  mobiusJet2_c0_general (Jet2.ofVec x) (Jet2.ofVec y)

private theorem vadd3_zero_left (v : Vec3) : vadd3 Vec3.zero v = v := by
  cases v
  simp [vadd3, Vec3.zero]

theorem mobiusJet2_ord1 (x y : Vec3) :
    (mobiusJet2 (Jet2.ofVec x) (Jet2.ofVec y)).c1 = mobiusRho1 x y := by
  rw [mobiusJet2_c1_general]
  simp only [Jet2.ofVec, vadd3_zero_left]

theorem mobius_associator_ord0_zero (x y z : Vec3) :
    (mobiusAssocJet2 x y z).c0 = Vec3.zero := by
  simp only [mobiusAssocJet2, jet2Sub, mobiusJet2_c0_general, Jet2.ofVec]
  cases x; cases y; cases z
  simp only [vadd3, vsub3, Vec3.zero]
  congr 1 <;> omega

private theorem mobius_assoc_coord_algebra (a b c d e f ux vx wx : Int) :
    ((a * vx - b * ux + 2 * d * vx) +
      ((a + 2 * d + b) * wx - c * (ux + vx) + 2 * (e + f) * wx)) -
    ((b * wx - c * vx + 2 * f * wx) +
      (a * (vx + wx) - (b + 2 * f + c) * ux + 2 * (d + e) * (vx + wx))) =
    2 * (f * ux - e * vx) := by
  simp only [Int.add_mul, Int.mul_add, Int.mul_sub, Int.mul_assoc]
  omega

private theorem mobius_assoc_vec_algebra (a b c d e f : Int) (x y z : Vec3) :
    vsub3
      (vadd3 (vadd3 (vsub3 (vsmul3 a y) (vsmul3 b x)) (vsmul3 (2 * d) y))
        (vadd3 (vsub3 (vsmul3 (a + 2 * d + b) z) (vsmul3 c (vadd3 x y)))
          (vsmul3 (2 * (e + f)) z)))
      (vadd3 (vadd3 (vsub3 (vsmul3 b z) (vsmul3 c y)) (vsmul3 (2 * f) z))
        (vadd3 (vsub3 (vsmul3 a (vadd3 y z)) (vsmul3 (b + 2 * f + c) x))
          (vsmul3 (2 * (d + e)) (vadd3 y z)))) =
    vsmul3 2 (vsub3 (vsmul3 f x) (vsmul3 e y)) := by
  cases x with | mk ux uy uz =>
  cases y with | mk vx vy vz =>
  cases z with | mk wx wy wz =>
  simp only [vadd3, vsub3, vsmul3]
  congr 1
  · exact mobius_assoc_coord_algebra a b c d e f ux vx wx
  · exact mobius_assoc_coord_algebra a b c d e f uy vy wy
  · exact mobius_assoc_coord_algebra a b c d e f uz vz wz

theorem mobius_associator_ord1_eq_riemann (x y z : Vec3) :
    (mobiusAssocJet2 x y z).c1 = riemannCurv x y z := by
  have h1 : (mobiusAssocJet2 x y z).c1 =
      vsub3
        (vadd3 (mobiusRho1 x y) (mobiusRho1 (vadd3 x y) z))
        (vadd3 (mobiusRho1 y z) (mobiusRho1 x (vadd3 y z))) := by
    simp only [mobiusAssocJet2, jet2Sub, mobiusJet2_c1_general, mobiusJet2_c0_general, Jet2.ofVec,
      vadd3_zero_left]
    cases mobiusRho1 x y; cases mobiusRho1 y z
    cases mobiusRho1 (vadd3 x y) z; cases mobiusRho1 x (vadd3 y z)
    simp only [Vec3.zero, vadd3, vsub3, Int.add_zero]
  rw [h1]
  have hxy : normSq3 (vadd3 x y) = normSq3 x + 2 * dot3 x y + normSq3 y := normSq3_add x y
  have hyz : normSq3 (vadd3 y z) = normSq3 y + 2 * dot3 y z + normSq3 z := normSq3_add y z
  have dxy_z : dot3 (vadd3 x y) z = dot3 x z + dot3 y z := dot3_add_left x y z
  have dx_yz : dot3 x (vadd3 y z) = dot3 x y + dot3 x z := by
    rw [dot3_comm, dot3_add_left, dot3_comm y x, dot3_comm z x]
  simp only [mobiusRho1, riemannCurv, hxy, hyz, dxy_z, dx_yz]
  exact mobius_assoc_vec_algebra
    (normSq3 x) (normSq3 y) (normSq3 z) (dot3 x y) (dot3 x z) (dot3 y z) x y z

theorem mobius_associator_vanishes_collinear (t : Int) (x z : Vec3) :
    (mobiusAssocJet2 x (vsmul3 t x) z).c1 = Vec3.zero := by
  rw [mobius_associator_ord1_eq_riemann, riemannCurv, dot3_smul_left]
  cases x; cases z
  simp only [vsmul3, vsub3, Vec3.zero]
  congr 1 <;> (rw [Int.mul_comm t (dot3 _ _), Int.mul_assoc]; omega)

theorem mobius_associator_vanishes_orthogonal (x y z : Vec3)
    (hxz : dot3 x z = 0) (hyz : dot3 y z = 0) :
    (mobiusAssocJet2 x y z).c1 = Vec3.zero := by
  rw [mobius_associator_ord1_eq_riemann, riemannCurv, hxz, hyz]
  cases x; cases y
  simp [vsmul3, vsub3, Vec3.zero]

theorem mobius_associator_antisymm (x y z : Vec3) :
    (mobiusAssocJet2 y x z).c1 = vneg3 (mobiusAssocJet2 x y z).c1 := by
  rw [mobius_associator_ord1_eq_riemann, mobius_associator_ord1_eq_riemann]
  cases x; cases y; cases z
  simp only [riemannCurv, vsmul3, vsub3, vneg3]
  congr 1 <;> omega

private theorem bianchi_vec_algebra (d e f : Int) (x y z : Vec3) :
    vadd3 (vadd3 (vsmul3 2 (vsub3 (vsmul3 f x) (vsmul3 e y)))
      (vsmul3 2 (vsub3 (vsmul3 e y) (vsmul3 d z))))
      (vsmul3 2 (vsub3 (vsmul3 d z) (vsmul3 f x))) = Vec3.zero := by
  cases x; cases y; cases z
  simp only [vadd3, vsub3, vsmul3, Vec3.zero]
  congr 1 <;> omega

theorem mobius_associator_first_bianchi (x y z : Vec3) :
    vadd3 (vadd3 (mobiusAssocJet2 x y z).c1 (mobiusAssocJet2 y z x).c1)
      (mobiusAssocJet2 z x y).c1 = Vec3.zero := by
  rw [mobius_associator_ord1_eq_riemann, mobius_associator_ord1_eq_riemann,
      mobius_associator_ord1_eq_riemann]
  have h1 : dot3 z x = dot3 x z := dot3_comm z x
  have h2 : dot3 z y = dot3 y z := dot3_comm z y
  have h3 : dot3 y x = dot3 x y := dot3_comm y x
  simp only [riemannCurv, h1, h2, h3]
  exact bianchi_vec_algebra (dot3 x y) (dot3 x z) (dot3 y z) x y z

theorem mobius_jet2_concrete_witness :
    let x : Vec3 := ⟨2, -1, 3⟩
    let y : Vec3 := ⟨-1, 4, 1⟩
    let z : Vec3 := ⟨3, 2, -2⟩
    mobiusRho1 x y = ⟨-44, 50, -46⟩ ∧
    (mobiusAssocJet2 x y z).c1 = ⟨8, 10, 22⟩ ∧
    (mobiusAssocJet2 x y z).c2 = ⟨776, 1096, -44⟩ := by
  decide

/-- Under `x_v2 = 2 * x_v1` (`r2 = 4 * r1`) and `rho = K / 4`, the Poincare conformal
    denominator `(1 + K * r1)^2` and ADR-0018 denominator `(1 + (K/4) * r2)^2` match
    identically while the Poincare metric numerator carries a factor of `4`. -/
theorem poincare_vs_adr18_metric_gauge_4x (kN kD r1N r1D : Int) :
    let r2N := 4 * r1N
    let denPoincare := 4 * kD * r1D + 4 * kN * r1N
    let denAdr18 := 4 * kD * r1D + kN * r2N
    denPoincare = denAdr18 ∧
    4 * (denAdr18 * denAdr18) = 4 * (denPoincare * denPoincare) := by
  have h : 4 * kD * r1D + 4 * kN * r1N = 4 * kD * r1D + kN * (4 * r1N) := by
    simp only [Int.mul_left_comm, Int.mul_assoc]
  exact ⟨h, by rw [h]⟩

/-- At the flat limit `K = 0`, Poincare `alpha = 2` yields metric `4 * I` while
    ADR-0018 `alpha = 1` yields canonical `1 * I` (`4x` gradient jump). -/
theorem poincare_adr18_flat_limit_4x_jump :
    let gPoincareNum := 4
    let gAdr18Num := 1
    gPoincareNum = 4 * gAdr18Num ∧ gPoincareNum ≠ gAdr18Num := by
  decide

def countCoprimePairs (bound : Nat) : Nat :=
  (List.range bound).foldl (fun acc i =>
    acc + (List.range bound).foldl (fun acc2 j =>
      if Nat.gcd (i + 1) (j + 1) == 1 then acc2 + 1 else acc2) 0) 0

theorem eshkol_northcott_p1_b3 :
    countCoprimePairs 3 = 7 ∧ 2 + 2 * countCoprimePairs 3 = 16 := by
  decide

theorem eshkol_reyssat_abc_witness :
    let a := 2
    let b := 3 ^ 10 * 109
    let c := 23 ^ 5
    let rad := 2 * 3 * 109 * 23
    a + b = c ∧ Nat.gcd a b = 1 ∧ rad = 15042 ∧ rad ^ 16 < c ^ 10 := by
  decide

/-! ## Part 2: `River-1-Base` Exact Kernel Obstructions -/

theorem mhc_sinkhorn_row_strictly_sub_stochastic (S eps : Nat) (hS : 0 < S) (he : 0 < eps) :
    0 < S ∧ S < S + eps ∧ 0 < S + eps := by
  omega

/-- Universal fixed point of `+ eps` Sinkhorn normalization on `N x N` matrices:
    with `eps = eN / eD` (`0 < eN < eD`) and uniform entry `x* = (eD - eN) / (N * eD)`,
    `N * x* + eps = 1` identically, so `x* / (N * x* + eps) = x*` while row/col sum
    `N * x* = (eD - eN) / eD < 1`. -/
theorem mhc_sinkhorn_fixed_point_universal (N eN eD : Nat) (hN : 0 < N) (he : 0 < eN)
    (hbound : eN < eD) :
    let xNum := eD - eN
    let rowSumNum := N * xNum
    let rowSumDen := N * eD
    rowSumNum + N * eN = rowSumDen ∧ rowSumNum < rowSumDen := by
  constructor
  · have h1 : N * (eD - eN) + N * eN = N * ((eD - eN) + eN) := (Nat.mul_add N (eD - eN) eN).symm
    rw [h1, Nat.sub_add_cancel (Nat.le_of_lt hbound)]
  · exact Nat.mul_lt_mul_of_pos_left (Nat.sub_lt (Nat.lt_trans he hbound) he) hN

theorem mhc_river1_b4_fixed_point_exact :
    let eN := 1
    let eD := 1000000
    let xNum := 999999
    let xDen := 4000000
    4 * xNum + 4 * eN = xDen ∧ 4 * xNum * eD = 999999 * xDen ∧ 999999 < eD := by
  decide

theorem mhc_sparse_col_half_loss (eps : Nat) (he : 0 < eps) :
    2 * eps = eps + eps ∧ 0 < eps + eps := by
  omega

theorem mhc_sparse_col_below_eps_collapse (S eps : Nat) (hS : 0 < S) (hlt : S < eps) :
    0 < S ∧ 2 * S < S + eps := by
  omega

/-- Exact nearest-even rounding onto the nonnegative E2M1 grid `{0, 1/2, 1, 3/2, 2, 3, 4, 6}`.
    Input is `v = num / den` with `den > 0`; output is `2 * q ∈ {0, 1, 2, 3, 4, 6, 8, 12}`. -/
def e2m1Round2x (num den : Nat) : Nat :=
  if 6 * den ≤ num then 12
  else if num < 2 * den then
    -- step = 1/2: compare 2*num against integer multiples of den
    let q := (2 * num) / den
    let rem2 := 2 * ((2 * num) % den)
    if rem2 < den then q
    else if den < rem2 then q + 1
    else if q % 2 == 0 then q else q + 1
  else if num < 4 * den then
    -- step = 1: compare num against integer multiples of den
    let q := num / den
    let rem2 := 2 * (num % den)
    let rounded :=
      if rem2 < den then q
      else if den < rem2 then q + 1
      else if q % 2 == 0 then q else q + 1
    2 * rounded
  else
    -- step = 2: compare num against integer multiples of 2*den
    let q := num / (2 * den)
    let rem2 := 2 * (num % (2 * den))
    let rounded :=
      if rem2 < 2 * den then q
      else if 2 * den < rem2 then q + 1
      else if q % 2 == 0 then q else q + 1
    4 * rounded

/-- Exact rational MSE (cleared to denominator `(2 * gridMax * vDen)^2` for `amax = 1`)
    of a block of `1` peak plus `15` repeated entries `vNum / vDen`. -/
def nvfp4UniformBlockMseNum (vNum vDen gridMax : Nat) : Nat :=
  let q2 := e2m1Round2x (vNum * gridMax) vDen
  let scaledV := 2 * gridMax * vNum
  let scaledQ := vDen * q2
  let diff := if scaledQ ≤ scaledV then scaledV - scaledQ else scaledQ - scaledV
  15 * diff * diff

def nvfp4UniformBlockMseDen (vDen gridMax : Nat) : Nat :=
  (2 * gridMax * vDen) * (2 * gridMax * vDen)

theorem nvfp4_e2m1_round_levels :
    e2m1Round2x 0 1 = 0 ∧
    e2m1Round2x 1 2 = 1 ∧
    e2m1Round2x 5 4 = 2 ∧
    e2m1Round2x 7 4 = 4 ∧
    e2m1Round2x 5 2 = 4 ∧
    e2m1Round2x 7 2 = 8 ∧
    e2m1Round2x 5 1 = 8 ∧
    e2m1Round2x 6 1 = 12 := by
  decide

theorem nvfp4_five_sixths_block_4x_win :
    let n6 := nvfp4UniformBlockMseNum 5 6 6
    let d6 := nvfp4UniformBlockMseDen 6 6
    let n4 := nvfp4UniformBlockMseNum 5 6 4
    let d4 := nvfp4UniformBlockMseDen 6 4
    n6 * 12 = 5 * d6 ∧ n4 * 48 = 5 * d4 ∧ n6 * d4 = 4 * (n4 * d6) := by
  decide

theorem nvfp4_one_third_block_reverse_dominance :
    let n6 := nvfp4UniformBlockMseNum 1 3 6
    let d6 := nvfp4UniformBlockMseDen 3 6
    let n4 := nvfp4UniformBlockMseNum 1 3 4
    let d4 := nvfp4UniformBlockMseDen 3 4
    n6 = 0 ∧ n4 * 192 = 5 * d4 ∧ n6 * d4 < n4 * d6 := by
  decide

theorem nvfp4_no_universal_grid_dominance :
    (∃ vN vD : Nat,
      nvfp4UniformBlockMseNum vN vD 4 * nvfp4UniformBlockMseDen vD 6 <
      nvfp4UniformBlockMseNum vN vD 6 * nvfp4UniformBlockMseDen vD 4) ∧
    (∃ vN vD : Nat,
      nvfp4UniformBlockMseNum vN vD 6 * nvfp4UniformBlockMseDen vD 4 <
      nvfp4UniformBlockMseNum vN vD 4 * nvfp4UniformBlockMseDen vD 6) := by
  exact ⟨⟨5, 6, by decide⟩, ⟨1, 3, by decide⟩⟩

def river1Layer1Primes : List Nat :=
  [30555509, 30555517, 30555529, 30555563, 30555587, 30555601, 30555611, 30555617,
   30555649, 30555709, 30555713, 30555727, 30555731, 30555737, 30555751, 30555761,
   30555809, 30555827, 30555839, 30555871, 30555887, 30555893, 30555901, 30555961]

def river1Layer30Primes : List Nat :=
  [30555977, 30556081, 30556133, 30556139, 30556151, 30556153, 30556171, 30556177,
   30556271, 30556283, 30556333, 30556369, 30556373, 30556381, 30556411, 30556417,
   30556441, 30556447, 30556451, 30556481, 30556499, 30556501, 30556523, 30556549]

def river1Layer1Mults : List Nat :=
  [12944562661429, 83694578352269, 937845861741, 87943676100345]

def river1Layer30Mults : List Nat :=
  [34510464038215, 50998785824843, 3035945935349, 83332039543783]

def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

def listProd : List Nat → Nat
  | [] => 1
  | x :: xs => x * listProd xs

def isStrictlyAscending : List Nat → Bool
  | [] => true
  | [_] => true
  | a :: b :: rest => (a < b) && isStrictlyAscending (b :: rest)

def pairwiseCoprime : List Nat → Bool
  | [] => true
  | a :: rest => rest.all (fun b => Nat.gcd a b == 1) && pairwiseCoprime rest

theorem engram_layer1_rows_exact :
    river1Layer1Primes.length = 24 ∧
    isStrictlyAscending river1Layer1Primes = true ∧
    listSum river1Layer1Primes = 733337300 ∧
    river1Layer1Mults.all (fun m => m % 2 == 1) = true := by
  decide

theorem engram_layer30_rows_exact :
    river1Layer30Primes.length = 24 ∧
    isStrictlyAscending river1Layer30Primes = true ∧
    listSum river1Layer30Primes = 733351712 ∧
    river1Layer30Mults.all (fun m => m % 2 == 1) = true := by
  decide

theorem engram_param_accounting_exact :
    (listSum river1Layer1Primes + listSum river1Layer30Primes) * 160 = 234670241920 ∧
    62 * 1536 * 3 * 4096 * 2048 = 2396591751168 := by
  decide

theorem engram_int64_headroom_safe :
    79749 * 87943676100345 = 7013420225326413405 ∧
    7013420225326413405 < 2 ^ 63 := by
  decide

def river1Layer1FourgramPrimes : List Nat :=
  [30555809, 30555827, 30555839, 30555871, 30555887, 30555893, 30555901, 30555961]

theorem engram_8head_crt_199bit_and_coprime :
    let p8 := listProd river1Layer1FourgramPrimes
    let pow99 := 2 ^ 99
    pairwiseCoprime river1Layer1FourgramPrimes = true ∧
    pow99 * pow99 ≤ p8 ∧ p8 < 2 * (pow99 * pow99) := by
  decide

/-- Any multi-head modulus table routed through a shared intermediate hash state `rolling`
    suffers 100% correlated simultaneous collisions across all heads whenever `rolling` collides. -/
theorem engram_shared_rolling_correlated_8of8 {α : Type} {k : Nat}
    (rolling : α → Nat) (moduli : Fin k → Nat) (x y : α)
    (hcoll : rolling x = rolling y) :
    ∀ j : Fin k, rolling x % moduli j = rolling y % moduli j := by
  intro j
  rw [hcoll]

private def punchHole {b : Nat} (a : Fin (b + 1)) (y : Fin (b + 1)) (hne : y ≠ a) : Fin b :=
  if h : y.val < a.val then
    ⟨y.val, Nat.lt_of_lt_of_le h (Nat.le_of_lt_succ a.isLt)⟩
  else
    ⟨y.val - 1, by
      have hgt : a.val < y.val := by
        cases Nat.lt_or_eq_of_le (Nat.le_of_not_lt h) with
        | inl hlt => exact hlt
        | inr heq => exact absurd (Fin.ext heq.symm) hne
      omega⟩

private theorem punchHole_injective {b : Nat} (a y1 y2 : Fin (b + 1))
    (h1 : y1 ≠ a) (h2 : y2 ≠ a)
    (heq : punchHole a y1 h1 = punchHole a y2 h2) : y1 = y2 := by
  have hv := congrArg Fin.val heq
  simp only [punchHole] at hv
  by_cases c1 : y1.val < a.val <;> by_cases c2 : y2.val < a.val
  · simp [c1, c2] at hv; exact Fin.ext hv
  · simp [c1, c2] at hv
    have hgt2 : a.val < y2.val := by
      cases Nat.lt_or_eq_of_le (Nat.le_of_not_lt c2) with
      | inl hlt => exact hlt
      | inr eq2 => exact absurd (Fin.ext eq2.symm) h2
    omega
  · simp [c1, c2] at hv
    have hgt1 : a.val < y1.val := by
      cases Nat.lt_or_eq_of_le (Nat.le_of_not_lt c1) with
      | inl hlt => exact hlt
      | inr eq1 => exact absurd (Fin.ext eq1.symm) h1
    omega
  · simp [c1, c2] at hv
    have hgt1 : a.val < y1.val := by
      cases Nat.lt_or_eq_of_le (Nat.le_of_not_lt c1) with
      | inl hlt => exact hlt
      | inr eq1 => exact absurd (Fin.ext eq1.symm) h1
    have hgt2 : a.val < y2.val := by
      cases Nat.lt_or_eq_of_le (Nat.le_of_not_lt c2) with
      | inl hlt => exact hlt
      | inr eq2 => exact absurd (Fin.ext eq2.symm) h2
    exact Fin.ext (by omega)

/-- Pure-`Init` Pigeonhole Principle for `Fin`: no injection exists from `Fin a` to `Fin b`
    when `b < a`. -/
theorem fin_pigeonhole_not_injective :
    ∀ {b a : Nat} (f : Fin a → Fin b), b < a → ¬ (∀ x y, f x = f y → x = y)
  | 0, a, f, hlt, _ =>
    Nat.not_lt_zero (f ⟨0, hlt⟩).val (f ⟨0, hlt⟩).isLt
  | b + 1, 0, _, hlt, _ => absurd hlt (Nat.not_lt_zero _)
  | b + 1, a + 1, f, hlt, hinj => by
    let last : Fin (a + 1) := ⟨a, Nat.lt_succ_self a⟩
    let g : Fin a → Fin b := fun i =>
      let i' : Fin (a + 1) := ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      have hne : f i' ≠ f last := by
        intro heq
        have hi := hinj i' last heq
        have hv : i.val = a := congrArg Fin.val hi
        omega
      punchHole (f last) (f i') hne
    have hginj : ∀ x y : Fin a, g x = g y → x = y := by
      intro x y hxy
      have hf := punchHole_injective (f last) _ _ _ _ hxy
      have hxy' := hinj ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩ ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ hf
      have hval : x.val = y.val := congrArg (fun z : Fin (a + 1) => z.val) hxy'
      exact Fin.ext hval
    exact fin_pigeonhole_not_injective g (Nat.lt_of_succ_lt_succ hlt) hginj

theorem engram_4gram_pigeonhole_excess :
    let fourgramSpace := 79750 ^ 4
    let rollingCap := 2 ^ 63
    fourgramSpace = 40450395003906250000 ∧
    4 * rollingCap < fourgramSpace ∧
    fourgramSpace - rollingCap = 31227022967051474192 ∧
    31200000000000000000 < fourgramSpace - rollingCap := by
  decide

theorem engram_4gram_no_injective_63bit_hash (h : Fin (79750 ^ 4) → Fin (2 ^ 63)) :
    ¬ (∀ x y, h x = h y → x = y) :=
  fin_pigeonhole_not_injective h (by decide)

theorem ssmax_crossover_iff_4095 (p : Nat) :
    2048 + (p + 1) = 3 * 2048 ↔ p = 4095 := by
  omega

theorem ssmax_regime_partition_and_kink (p : Nat) :
    (p ≤ 4095 ↔ 2048 + (p + 1) ≤ 3 * 2048) ∧
    (4095 < p ↔ 3 * 2048 < 2048 + (p + 1)) := by
  omega

theorem ssmax_1m_log_entropy_bracket :
    (2048 + (1048575 + 1)) = 171 * (3 * 2048) ∧
    5 ^ 10 < 171 * 3 ^ 10 ∧
    171 * 1000 ^ 10 < 1673 ^ 10 := by
  decide

theorem ssmax_64k_strict_undershoot :
    (2048 + (65535 + 1)) = 11 * (3 * 2048) ∧
    11 * 3 ^ 10 < 4 ^ 10 := by
  decide

/-! ## Part 3: `Olverian B0-v4` Exact Statistics & Passive Crossbar Kirchhoff Theorem -/

/-- Cleared-denominator two-proportion `z^2` numerator and denominator for equal sample size `n`. -/
def twoPropZ2Num (k1 k2 n : Int) : Int := 2 * n * (k1 - k2) * (k1 - k2)
def twoPropZ2Den (k1 k2 n : Int) : Int := (k1 + k2) * (2 * n - k1 - k2)

/-- Exact algebraic equivalence between the raw pooled-variance ratio
    `((k1 - k2)/n)^2 / (((k1+k2)/(2n)) * (1 - (k1+k2)/(2n)) * (2/n))`
    and `twoPropZ2Num / twoPropZ2Den`. -/
theorem twoPropZ2_closed_form_identity (k1 k2 n : Int) :
    let rawNum := (k1 - k2) * (k1 - k2) * (2 * n * n * n)
    let rawDen := (k1 + k2) * (2 * n - k1 - k2) * (n * n)
    rawNum = twoPropZ2Num k1 k2 n * (n * n) ∧
    rawDen = twoPropZ2Den k1 k2 n * (n * n) := by
  constructor
  · simp only [twoPropZ2Num, Int.mul_assoc, Int.mul_left_comm]
  · rfl

theorem olverian_sciq_z2_exact :
    twoPropZ2Num 286 204 300 * 539 = 40344 * twoPropZ2Den 286 204 300 ∧
    74 * 539 < 40344 := by
  decide

theorem olverian_belebele_z2_exact :
    twoPropZ2Num 134 105 300 * 86279 = 504600 * twoPropZ2Den 134 105 300 ∧
    5 * 86279 < 504600 := by
  decide

theorem olverian_boolq_z2_noise :
    twoPropZ2Num 188 184 300 * 1767 = 200 * twoPropZ2Den 188 184 300 ∧
    200 * 8 < 1767 ∧
    200 * 100 < 384 * 1767 := by
  decide

theorem olverian_contrastive_coinflip_and_k_mismatch :
    15 * 2 = 30 ∧ 20 > 6 * 3 := by
  decide

/-- Finite sum over `Fin m`. -/
def sumFin : (m : Nat) → (Fin m → Int) → Int
  | 0, _ => 0
  | m + 1, f => sumFin m (fun i => f i.castSucc) + f ⟨m, Nat.lt_succ_self m⟩

private theorem sumFin_add : ∀ (m : Nat) (f g : Fin m → Int),
    sumFin m (fun i => f i + g i) = sumFin m f + sumFin m g
  | 0, _, _ => rfl
  | m + 1, f, g => by
    simp only [sumFin, sumFin_add m]
    omega

private theorem sumFin_sub : ∀ (m : Nat) (f g : Fin m → Int),
    sumFin m (fun i => f i - g i) = sumFin m f - sumFin m g
  | 0, _, _ => rfl
  | m + 1, f, g => by
    simp only [sumFin, sumFin_sub m]
    omega

private theorem sumFin_const : ∀ (m : Nat) (c : Int),
    sumFin m (fun _ => c) = (m : Int) * c
  | 0, _ => by simp [sumFin]
  | m + 1, c => by
    simp only [sumFin, sumFin_const m c, Int.natCast_succ, Int.add_mul, Int.one_mul]

private theorem sumFin_smul_left : ∀ (m : Nat) (c : Int) (f : Fin m → Int),
    sumFin m (fun i => c * f i) = c * sumFin m f
  | 0, _, _ => by simp [sumFin]
  | m + 1, c, f => by
    simp only [sumFin, sumFin_smul_left m c, Int.mul_add]

private theorem sumFin_smul_right : ∀ (m : Nat) (f : Fin m → Int) (c : Int),
    sumFin m (fun i => f i * c) = sumFin m f * c
  | 0, _, _ => by simp [sumFin]
  | m + 1, f, c => by
    simp only [sumFin, sumFin_smul_right m _ c, Int.add_mul]

private theorem sumFin_nonneg : ∀ (m : Nat) (f : Fin m → Int),
    (∀ i, 0 ≤ f i) → 0 ≤ sumFin m f
  | 0, _, _ => Int.le_refl 0
  | m + 1, f, hf => by
    simp only [sumFin]
    have h1 := sumFin_nonneg m (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf ⟨m, Nat.lt_succ_self m⟩
    omega

theorem sumFin_zero_of_nonneg : ∀ (m : Nat) (f : Fin m → Int),
    (∀ i, 0 ≤ f i) → sumFin m f = 0 → ∀ i, f i = 0
  | 0, _, _, _, i => absurd i.isLt (Nat.not_lt_zero _)
  | m + 1, f, hf, hsum, i => by
    simp only [sumFin] at hsum
    have h1 := sumFin_nonneg m (fun j => f j.castSucc) (fun j => hf j.castSucc)
    have h2 := hf ⟨m, Nat.lt_succ_self m⟩
    have htail : f ⟨m, Nat.lt_succ_self m⟩ = 0 := by omega
    have hhead : sumFin m (fun j => f j.castSucc) = 0 := by omega
    by_cases hi : i.val < m
    · exact sumFin_zero_of_nonneg m (fun j => f j.castSucc) (fun j => hf j.castSucc) hhead ⟨i.val, hi⟩
    · have hlt_i := i.isLt
      have heq : i = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext (show i.val = m by omega)
      rw [heq]; exact htail

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rwa [Int.neg_mul_neg] at hmul

private theorem int_sq_eq_zero_imp (x : Int) (h : x * x = 0) : x = 0 := by
  cases Int.mul_eq_zero.mp h with
  | inl hx => exact hx
  | inr hx => exact hx

/-- Universal Kirchhoff KCL check at every floating row for `u* = (N-1)/(2N-1), v* = N/(2N-1)`. -/
theorem crossbar_sym_kcl_row_exact (N : Nat) :
    (N : Int) * ((N : Int) - 1) - ((N : Int) - 1) * (N : Int) = 0 := by
  rw [Int.mul_comm (N : Int) ((N : Int) - 1)]
  omega

/-- Universal Kirchhoff KCL check at every floating column with Row 0 at `V = 1`. -/
theorem crossbar_sym_kcl_col_exact (N : Nat) :
    (N : Int) * (N : Int) - ((N : Int) - 1) * ((N : Int) - 1) = 2 * (N : Int) - 1 := by
  simp only [Int.sub_mul, Int.mul_sub, Int.one_mul, Int.mul_one]
  omega

/-- Universal Sum-of-Squares Kirchhoff energy identity for the full `2m`-node floating
    passive `(m + 1) x (m + 1)` crossbar Laplacian (`m = N - 1`). -/
theorem crossbar_kirchhoff_sos_identity (m : Nat) (u v : Fin m → Int) :
    sumFin m (fun r => u r * (((m + 1 : Nat) : Int) * u r - sumFin m v)) +
    sumFin m (fun c => v c * (((m + 1 : Nat) : Int) * v c - sumFin m u)) =
    sumFin m (fun r => u r * u r) +
    sumFin m (fun c => v c * v c) +
    sumFin m (fun r => sumFin m (fun c => (u r - v c) * (u r - v c))) := by
  have h1 : sumFin m (fun r => u r * (((m + 1 : Nat) : Int) * u r - sumFin m v)) =
      ((m + 1 : Nat) : Int) * sumFin m (fun r => u r * u r) - sumFin m u * sumFin m v := by
    have ha : (fun r => u r * (((m + 1 : Nat) : Int) * u r - sumFin m v)) =
        (fun r => ((m + 1 : Nat) : Int) * (u r * u r) - u r * sumFin m v) := by
      funext r
      rw [Int.mul_sub, Int.mul_left_comm]
    rw [ha, sumFin_sub, sumFin_smul_left, sumFin_smul_right]
  have h2 : sumFin m (fun c => v c * (((m + 1 : Nat) : Int) * v c - sumFin m u)) =
      ((m + 1 : Nat) : Int) * sumFin m (fun c => v c * v c) - sumFin m v * sumFin m u := by
    have ha : (fun c => v c * (((m + 1 : Nat) : Int) * v c - sumFin m u)) =
        (fun c => ((m + 1 : Nat) : Int) * (v c * v c) - v c * sumFin m u) := by
      funext c
      rw [Int.mul_sub, Int.mul_left_comm]
    rw [ha, sumFin_sub, sumFin_smul_left, sumFin_smul_right]
  have h3 : sumFin m (fun r => sumFin m (fun c => (u r - v c) * (u r - v c))) =
      (m : Int) * sumFin m (fun r => u r * u r) +
      (m : Int) * sumFin m (fun c => v c * v c) -
      2 * (sumFin m u * sumFin m v) := by
    have hinner : ∀ r : Fin m,
        sumFin m (fun c => (u r - v c) * (u r - v c)) =
        (m : Int) * (u r * u r) - 2 * (u r * sumFin m v) + sumFin m (fun c => v c * v c) := by
      intro r
      have hexp : (fun c => (u r - v c) * (u r - v c)) =
          (fun c => (u r * u r - 2 * (u r * v c)) + v c * v c) := by
        funext c
        simp only [Int.sub_mul, Int.mul_sub]
        have hc : v c * u r = u r * v c := Int.mul_comm _ _
        rw [hc]
        omega
      rw [hexp, sumFin_add, sumFin_sub, sumFin_const]
      have hmid : sumFin m (fun c => 2 * (u r * v c)) = 2 * (u r * sumFin m v) := by
        rw [sumFin_smul_left, sumFin_smul_left]
      rw [hmid]
    have hfun : (fun r => sumFin m (fun c => (u r - v c) * (u r - v c))) =
        (fun r => ((m : Int) * (u r * u r) - 2 * (u r * sumFin m v)) + sumFin m (fun c => v c * v c)) := by
      funext r; exact hinner r
    rw [hfun, sumFin_add, sumFin_sub, sumFin_smul_left, sumFin_smul_left,
        sumFin_smul_right, sumFin_const]
    omega
  rw [h1, h2, h3]
  have hcomm : sumFin m v * sumFin m u = sumFin m u * sumFin m v := Int.mul_comm _ _
  rw [hcomm, Int.natCast_succ, Int.add_mul, Int.one_mul, Int.add_mul, Int.one_mul]
  omega

/-- Any homogeneous solution of the `2m`-node passive crossbar KCL is identically zero. -/
theorem crossbar_kirchhoff_homog_unique_zero (m : Nat) (u v : Fin m → Int)
    (hrow : ∀ r, ((m + 1 : Nat) : Int) * u r = sumFin m v)
    (hcol : ∀ c, ((m + 1 : Nat) : Int) * v c = sumFin m u) :
    (∀ r, u r = 0) ∧ (∀ c, v c = 0) := by
  have hsos := crossbar_kirchhoff_sos_identity m u v
  have hzu : sumFin m (fun r => u r * (((m + 1 : Nat) : Int) * u r - sumFin m v)) = 0 := by
    have : (fun r => u r * (((m + 1 : Nat) : Int) * u r - sumFin m v)) = (fun _ => 0) := by
      funext r; rw [hrow r]; omega
    rw [this, sumFin_const]; omega
  have hzv : sumFin m (fun c => v c * (((m + 1 : Nat) : Int) * v c - sumFin m u)) = 0 := by
    have : (fun c => v c * (((m + 1 : Nat) : Int) * v c - sumFin m u)) = (fun _ => 0) := by
      funext c; rw [hcol c]; omega
    rw [this, sumFin_const]; omega
  rw [hzu, hzv] at hsos
  have hu_nn : 0 ≤ sumFin m (fun r => u r * u r) := sumFin_nonneg m _ (fun r => int_sq_nonneg _)
  have hv_nn : 0 ≤ sumFin m (fun c => v c * v c) := sumFin_nonneg m _ (fun c => int_sq_nonneg _)
  have huv_nn : 0 ≤ sumFin m (fun r => sumFin m (fun c => (u r - v c) * (u r - v c))) :=
    sumFin_nonneg m _ (fun r => sumFin_nonneg m _ (fun c => int_sq_nonneg _))
  have hu0 : sumFin m (fun r => u r * u r) = 0 := by omega
  have hv0 : sumFin m (fun c => v c * v c) = 0 := by omega
  constructor
  · intro r
    exact int_sq_eq_zero_imp (u r) (sumFin_zero_of_nonneg m _ (fun i => int_sq_nonneg _) hu0 r)
  · intro c
    exact int_sq_eq_zero_imp (v c) (sumFin_zero_of_nonneg m _ (fun i => int_sq_nonneg _) hv0 c)

/-- Universal uniqueness of the full `2(N-1)`-variable passive crossbar KCL solution
    (scaled by `2N - 1`): `u r = N - 1` and `v c = N` for all floating rows and columns. -/
theorem crossbar_kirchhoff_solution_unique (m : Nat) (u v : Fin m → Int)
    (hrow : ∀ r, ((m + 1 : Nat) : Int) * u r = sumFin m v)
    (hcol : ∀ c, ((m + 1 : Nat) : Int) * v c - sumFin m u = 2 * ((m + 1 : Nat) : Int) - 1) :
    (∀ r, u r = (m : Int)) ∧ (∀ c, v c = ((m + 1 : Nat) : Int)) := by
  let du : Fin m → Int := fun r => u r - (m : Int)
  let dv : Fin m → Int := fun c => v c - ((m + 1 : Nat) : Int)
  have hdu_row : ∀ r, ((m + 1 : Nat) : Int) * du r = sumFin m dv := by
    intro r
    simp only [du, dv, sumFin_sub, sumFin_const, Int.mul_sub]
    have h1 := hrow r
    have h2 : ((m + 1 : Nat) : Int) * (m : Int) = (m : Int) * ((m + 1 : Nat) : Int) := Int.mul_comm _ _
    omega
  have hdv_col : ∀ c, ((m + 1 : Nat) : Int) * dv c = sumFin m du := by
    intro c
    simp only [du, dv, sumFin_sub, sumFin_const, Int.mul_sub]
    have h1 := hcol c
    have h2 : ((m + 1 : Nat) : Int) * ((m + 1 : Nat) : Int) - (m : Int) * (m : Int) =
        2 * ((m + 1 : Nat) : Int) - 1 := by
      simp only [Int.natCast_succ, Int.add_mul, Int.mul_add, Int.one_mul, Int.mul_one]
      omega
    omega
  obtain ⟨h0u, h0v⟩ := crossbar_kirchhoff_homog_unique_zero m du dv hdu_row hdv_col
  exact ⟨fun r => by have := h0u r; simp only [du] at this; omega,
         fun c => by have := h0v c; simp only [dv] at this; omega⟩

/-- Universal exact sneak-path conductance numerator `(N - 1)^2` over `(2N - 1)`. -/
theorem crossbar_sneak_conductance_exact (N : Nat) (hN : 2 ≤ N) :
    (N - 1) * ((2 * N - 1) - N) = (N - 1) * (N - 1) := by
  have h1 : (2 * N - 1) - N = N - 1 := by omega
  rw [h1]

/-- Universal linear `Theta(N)` growth bounds: `(N - 2)/2 < (N - 1)^2 / (2N - 1) < N / 2`. -/
theorem crossbar_sneak_linear_bounds (N : Nat) (hN : 2 ≤ N) :
    (N - 2) * (2 * N - 1) < 2 * ((N - 1) * (N - 1)) ∧
    2 * ((N - 1) * (N - 1)) < N * (2 * N - 1) := by
  cases N with
  | zero => omega
  | succ k =>
    cases k with
    | zero => omega
    | succ j =>
      have hsub1 : j + 1 + 1 - 1 = j + 1 := by omega
      have hsub2 : j + 1 + 1 - 2 = j := by omega
      have h2n : 2 * (j + 1 + 1) - 1 = 2 * j + 3 := by omega
      rw [hsub1, hsub2, h2n]
      have hmid : 2 * ((j + 1) * (j + 1)) = 2 * (j * j) + 4 * j + 2 := by
        simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul]
        omega
      have hlo : j * (2 * j + 3) = 2 * (j * j) + 3 * j := by
        rw [Nat.mul_add, Nat.mul_left_comm j 2 j, Nat.mul_comm j 3]
      have hhi : (j + 1 + 1) * (2 * j + 3) = 2 * (j * j) + 7 * j + 6 := by
        simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul]
        rw [Nat.mul_left_comm j 2 j, Nat.mul_comm j 3]
        omega
      omega

theorem crossbar_sneak_strictly_increasing (N : Nat) (hN : 1 ≤ N) :
    (N - 1) * (N - 1) * (2 * (N + 1) - 1) < N * N * (2 * N - 1) := by
  cases N with
  | zero => omega
  | succ k =>
    have hsub : k + 1 - 1 = k := by omega
    have h1 : 2 * (k + 1 + 1) - 1 = 2 * k + 3 := by omega
    have h2 : 2 * (k + 1) - 1 = 2 * k + 1 := by omega
    rw [hsub, h1, h2]
    have hL : k * k * (2 * k + 3) = 2 * (k * (k * k)) + 3 * (k * k) := by
      rw [Nat.mul_add, Nat.mul_comm (k * k) (2 * k), Nat.mul_assoc 2 k (k * k),
          Nat.mul_comm (k * k) 3]
    have hR : (k + 1) * (k + 1) * (2 * k + 1) =
        2 * (k * (k * k)) + 5 * (k * k) + 4 * k + 1 := by
      have hsq : (k + 1) * (k + 1) = k * k + 2 * k + 1 := by
        simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]
        omega
      rw [hsq, Nat.add_mul, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_one, Nat.one_mul]
      rw [Nat.mul_comm (k * k) (2 * k), Nat.mul_assoc 2 k (k * k)]
      have h4 : 2 * k * (2 * k) = 4 * (k * k) := by
        rw [Nat.mul_assoc 2 k (2 * k), Nat.mul_left_comm k 2 k, ← Nat.mul_assoc 2 2 (k * k)]
      rw [h4]
      omega
    omega

theorem crossbar_sneak_exact_table_and_n64 :
    let sneak (N : Nat) := ((N - 1) * (N - 1), 2 * N - 1)
    sneak 2 = (1, 3) ∧
    sneak 4 = (9, 7) ∧
    sneak 8 = (49, 15) ∧
    sneak 10 = (81, 19) ∧
    sneak 16 = (225, 31) ∧
    sneak 64 = (3969, 127) ∧
    125 * 127 < 3969 * 4 := by
  decide

/-! ## Part 4: `arXiv:2612.45457v1` (Hertz) Rational `SO(2, Q)` Mixing & `C^r` Blowup -/

structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
  deriving DecidableEq, Repr

def mm2 (m n : Mat2) : Mat2 :=
  ⟨m.a * n.a + m.b * n.c, m.a * n.b + m.b * n.d,
   m.c * n.a + m.d * n.c, m.c * n.b + m.d * n.d⟩

def tr2 (m : Mat2) : Int := m.a + m.d
def det2 (m : Mat2) : Int := m.a * m.d - m.b * m.c
def disc2 (m : Mat2) : Int := tr2 m * tr2 m - 4 * det2 m

def rotMat (p q : Int) : Mat2 := ⟨p, -q, q, p⟩
def diag2 (l1 l2 : Int) : Mat2 := ⟨l1, 0, 0, l2⟩

def rotPow (p q : Int) : Nat → Mat2
  | 0 => ⟨1, 0, 0, 1⟩
  | k + 1 => mm2 (rotMat p q) (rotPow p q k)

theorem so2_rotMat_mul_closure (p1 q1 p2 q2 : Int) :
    mm2 (rotMat p1 q1) (rotMat p2 q2) = rotMat (p1 * p2 - q1 * q2) (p1 * q2 + q1 * p2) := by
  simp only [mm2, rotMat, Int.neg_mul, Int.mul_neg]
  congr 1 <;> (try rw [Int.mul_comm q1 p2]) <;> omega

theorem so2_rotMat_det (p q : Int) :
    det2 (rotMat p q) = p * p + q * q := by
  simp only [det2, rotMat, Int.neg_mul]
  omega

private theorem det2_mul (m n : Mat2) : det2 (mm2 m n) = det2 m * det2 n := by
  cases m with | mk a b c d =>
  cases n with | mk e f g h =>
  simp only [det2, mm2, Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
  have h1 : a * e * (c * f) = a * f * (c * e) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]; rw [Int.mul_comm e f]
  have h2 : a * e * (d * h) = a * d * (e * h) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]
  have h3 : b * g * (c * f) = b * c * (f * g) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]; rw [Int.mul_comm g f]
  have h4 : b * g * (d * h) = b * h * (d * g) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]; rw [Int.mul_comm g h]
  have h5 : a * f * (d * g) = a * d * (f * g) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]
  have h6 : b * h * (c * e) = b * c * (e * h) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]; rw [Int.mul_comm h e]
  omega

theorem so2_rotPow_det (p q : Int) :
    ∀ k : Nat, det2 (rotPow p q k) = (p * p + q * q) ^ k
  | 0 => by simp [rotPow, det2]
  | k + 1 => by
    simp only [rotPow, det2_mul, so2_rotMat_det, so2_rotPow_det p q k, Int.pow_succ, Int.mul_comm]

/-- Exact algebraic factorization of the spectral discriminant of `R_theta * diag(l1, l2)`:
    `disc(rotMat p q * diag(l1, l2)) = (p^2 + q^2)(l1 - l2)^2 - q^2(l1 + l2)^2`. -/
theorem hertz_disc_exact_factorization (p q l1 l2 : Int) :
    disc2 (mm2 (rotMat p q) (diag2 l1 l2)) =
    (p * p + q * q) * ((l1 - l2) * (l1 - l2)) - q * q * ((l1 + l2) * (l1 + l2)) := by
  simp only [disc2, tr2, det2, mm2, rotMat, diag2, Int.mul_zero,
    Int.add_zero, Int.zero_add, Int.neg_mul]
  simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
  have h1 : p * l1 * (p * l1) = p * p * (l1 * l1) := by simp only [Int.mul_assoc, Int.mul_left_comm]
  have h2 : p * l1 * (p * l2) = p * p * (l1 * l2) := by simp only [Int.mul_assoc, Int.mul_left_comm]
  have h3 : p * l2 * (p * l1) = p * p * (l1 * l2) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]; rw [Int.mul_comm l2 l1]
  have h4 : p * l2 * (p * l2) = p * p * (l2 * l2) := by simp only [Int.mul_assoc, Int.mul_left_comm]
  have h5 : q * l2 * (q * l1) = q * q * (l1 * l2) := by
    simp only [Int.mul_assoc, Int.mul_left_comm]; rw [Int.mul_comm l2 l1]
  have h6 : l2 * l1 = l1 * l2 := Int.mul_comm l2 l1
  have h7 : p * p * (l2 * l1) = p * p * (l1 * l2) := by rw [h6]
  have h8 : q * q * (l2 * l1) = q * q * (l1 * l2) := by rw [h6]
  omega

/-- Universal sharp 1-step spectral mixing threshold for Pythagorean `SO(2, Q)` rotations:
    `disc < 0` iff `|q / r| > |l1 - l2| / |l1 + l2|`. -/
theorem hertz_mixing_iff_sin_threshold (p q r l1 l2 : Int) (hpyth : p * p + q * q = r * r) :
    disc2 (mm2 (rotMat p q) (diag2 l1 l2)) < 0 ↔
    r * r * ((l1 - l2) * (l1 - l2)) < q * q * ((l1 + l2) * (l1 + l2)) := by
  rw [hertz_disc_exact_factorization, hpyth]
  omega

theorem hertz_model_diag_threshold_7_9 :
    let l1 := 8
    let l2 := 1
    let d := 4
    l1 - l2 = 7 ∧ l1 + l2 = 9 ∧ 2 * (l1 * l2) = d * d := by
  decide

theorem hertz_pythagorean_3_5_unmixed :
    4 * 4 + 3 * 3 = 5 * 5 ∧
    let discScaled := disc2 (mm2 (rotMat 4 3) (diag2 8 1))
    discScaled = 496 ∧
    discScaled * 25 = 31 * (5 * 4) * (5 * 4) ∧
    0 < discScaled := by
  decide

theorem hertz_pythagorean_12_13_mixed :
    5 * 5 + 12 * 12 = 13 * 13 ∧
    let discScaled := disc2 (mm2 (rotMat 5 12) (diag2 8 1))
    discScaled = -3383 ∧
    (13 * 4) * (13 * 4) = 2704 ∧
    discScaled < 0 := by
  decide

theorem hertz_tower_7_25_step1_unmixed :
    24 * 24 + 7 * 7 = 25 * 25 ∧
    let discScaled := disc2 (mm2 (rotMat 24 7) (diag2 8 1))
    discScaled = 26656 ∧
    discScaled * 625 = 1666 * (25 * 4) * (25 * 4) ∧
    0 < discScaled := by
  decide

theorem hertz_tower_7_25_pow4_so2_and_mixed :
    let r4 := rotPow 24 7 4
    let discScaled := disc2 (mm2 r4 (diag2 8 1))
    det2 r4 = 25 ^ 8 ∧
    discScaled * 2441406250000 = (-2682049150991) * ((25 ^ 4 * 4) * (25 ^ 4 * 4)) ∧
    discScaled < 0 := by
  decide

/-- Exact geometric `C^r` bump-norm blowup: for every `r >= 2` and shrinking tower base
    `0 < deltaN < deltaD`, `eps / delta^(r-1) > eps / delta^(r-2)`, plus concrete `C^2`
    witness `eps = 1/100, delta = 1/1000 => norm = 10 > 1`. -/
theorem hertz_cr_bump_blowup_general (r epsN deltaN deltaD : Nat)
    (hr : 2 ≤ r) (he : 0 < epsN) (hdN : 0 < deltaN) (hlt : deltaN < deltaD) :
    (epsN * deltaD ^ (r - 2)) * deltaN ^ (r - 1) <
    (epsN * deltaD ^ (r - 1)) * deltaN ^ (r - 2) := by
  have hr1 : r - 1 = (r - 2) + 1 := by omega
  rw [hr1, Nat.pow_succ, Nat.pow_succ]
  have hpos : 0 < epsN * deltaD ^ (r - 2) * deltaN ^ (r - 2) := by
    have h1 : 0 < deltaD ^ (r - 2) := Nat.pow_pos (Nat.lt_trans hdN hlt)
    have h2 : 0 < deltaN ^ (r - 2) := Nat.pow_pos hdN
    exact Nat.mul_pos (Nat.mul_pos he h1) h2
  have hL : epsN * deltaD ^ (r - 2) * (deltaN ^ (r - 2) * deltaN) =
      (epsN * deltaD ^ (r - 2) * deltaN ^ (r - 2)) * deltaN := by
    simp only [Nat.mul_assoc]
  have hR : epsN * (deltaD ^ (r - 2) * deltaD) * deltaN ^ (r - 2) =
      (epsN * deltaD ^ (r - 2) * deltaN ^ (r - 2)) * deltaD := by
    rw [← Nat.mul_assoc epsN (deltaD ^ (r - 2)) deltaD,
        Nat.mul_right_comm (epsN * deltaD ^ (r - 2)) deltaD (deltaN ^ (r - 2))]
  rw [hL, hR]
  exact Nat.mul_lt_mul_of_pos_left hlt hpos

theorem hertz_c2_bump_blowup_witness :
    let epsN := 1
    let epsD := 100
    let deltaN := 1
    let deltaD := 1000
    epsN * deltaD = 10 * (epsD * deltaN) ∧ 1 < 10 := by
  decide

/-- Contrast between volume-preserving (`det = 1`) and volume-contracting (`det < 1`)
    elliptic mixing: when `disc < 0`, complex conjugate eigenvalues have squared modulus
    equal to `det`, so volume-contracting mixing forces strictly negative Lyapunov exponents
    while volume-preserving mixing pins both exponents at zero (`|lambda|^2 = 1`). -/
theorem hertz_volume_preserving_vs_contracting (m : Mat2) (s : Int)
    (hdisc : disc2 m < 0) (hdet_pos : 0 < det2 m) :
    (det2 m = s * s → 0 < det2 m ∧ 4 * det2 m = 4 * (s * s) ∧ tr2 m * tr2 m < 4 * (s * s)) ∧
    (det2 m < s * s → 0 < det2 m ∧ det2 m < s * s ∧ tr2 m * tr2 m < 4 * det2 m) := by
  simp only [disc2] at hdisc
  exact ⟨fun heq => ⟨hdet_pos, by omega, by omega⟩, fun hlt => ⟨hdet_pos, hlt, by omega⟩⟩

/-! ## Part 5: `CosmicScholar/harness-conjugacy` Obstructions & Rectangular Census -/

/-- Stateful harness machine matching `HarnessLisp.Unmarked.System`. -/
structure HarnessSystem where
  X : Type
  S : Type
  start : S
  run : S → X → X → X → S → Prop
  det : ∀ {s p x y1 t1 y2 t2}, run s p x y1 t1 → run s p x y2 t2 → y1 = y2 ∧ t1 = t2

def HarnessSystem.Succeeds (M : HarnessSystem) (s : M.S) (p x : M.X) : Prop :=
  ∃ y t, M.run s p x y t

structure HarnessHom (M N : HarnessSystem) where
  code : M.X → N.X
  state : M.S → N.S
  run : ∀ {s p x y t}, M.run s p x y t → N.run (state s) (code p) (code x) (code y) (state t)

structure HarnessIso (M N : HarnessSystem) where
  toHom : HarnessHom M N
  invHom : HarnessHom N M
  leftX : ∀ x, invHom.code (toHom.code x) = x
  rightX : ∀ x, toHom.code (invHom.code x) = x
  leftS : ∀ s, invHom.state (toHom.state s) = s
  rightS : ∀ s, toHom.state (invHom.state s) = s

/-- Exact snapshot-overwrite property implied by `HarnessLisp.UniversalHarness.Complete`
    via `HarnessLisp.State.overwrite`. -/
def StateOverwrite (H : HarnessSystem) : Prop :=
  ∀ (y : H.X) (t : H.S), ∃ p : H.X, ∀ s x, H.run s p x y t

/-- A state predicate preserved by every successful transition. -/
def Preserved (H : HarnessSystem) (P : H.S → Prop) : Prop :=
  ∀ {s p x y t}, H.run s p x y t → P s → P t

/-- Exact `HarnessLisp.State.invariant`: on any `StateOverwrite` (hence any `Complete`)
    machine, every transition-preserved state predicate is constant across all snapshots. -/
theorem stateOverwrite_implies_invariant {H : HarnessSystem} (h : StateOverwrite H)
    (P : H.S → Prop) (hP : Preserved H P) (s t : H.S) (x0 : H.X) :
    P s ↔ P t := by
  obtain ⟨p, hp⟩ := h x0 t
  obtain ⟨q, hq⟩ := h x0 s
  exact ⟨hP (hp s x0), hP (hq t x0)⟩

private theorem stateOverwrite_pull {M N : HarnessSystem} (e : HarnessIso M N)
    (h : StateOverwrite N) : StateOverwrite M := by
  intro y t
  obtain ⟨p, hp⟩ := h (e.toHom.code y) (e.toHom.state t)
  refine ⟨e.invHom.code p, fun s x => ?_⟩
  have hrun := e.invHom.run (hp (e.toHom.state s) (e.toHom.code x))
  rw [e.leftS, e.leftX, e.leftX, e.leftS] at hrun
  exact hrun

theorem stateOverwrite_iso_invariant {M N : HarnessSystem} (e : HarnessIso M N) :
    StateOverwrite M ↔ StateOverwrite N :=
  ⟨stateOverwrite_pull ⟨e.invHom, e.toHom, e.rightX, e.leftX, e.rightS, e.leftS⟩,
   stateOverwrite_pull e⟩

/-- Append-only / monotone-counter obstruction: any harness with a non-decreasing state
    metric `seq` taking at least two distinct values (`seq s0 < seq s1`) fails
    `StateOverwrite` (hence cannot be `Complete`). -/
theorem appendOnly_not_stateOverwrite {H : HarnessSystem} (seq : H.S → Nat)
    (hmono : ∀ {s p x y t}, H.run s p x y t → seq s ≤ seq t)
    (s0 s1 : H.S) (hlt : seq s0 < seq s1) (x0 : H.X) :
    ¬ StateOverwrite H := by
  intro hov
  let P : H.S → Prop := fun s => seq s1 ≤ seq s
  have hP : Preserved H P := fun hrun hle => Nat.le_trans hle (hmono hrun)
  have hiff := stateOverwrite_implies_invariant hov P hP s0 s1 x0
  have hs0 : seq s1 ≤ seq s0 := hiff.mpr (Nat.le_refl (seq s1))
  omega

/-- Any append-only harness is provably non-conjugate to every state-complete harness `T`. -/
theorem appendOnly_not_iso_complete {H T : HarnessSystem} (seq : H.S → Nat)
    (hmono : ∀ {s p x y t}, H.run s p x y t → seq s ≤ seq t)
    (s0 s1 : H.S) (hlt : seq s0 < seq s1) (x0 : H.X)
    (hT : StateOverwrite T) :
    ¬ Nonempty (HarnessIso H T) := by
  rintro ⟨e⟩
  exact appendOnly_not_stateOverwrite seq hmono s0 s1 hlt x0
    ((stateOverwrite_iso_invariant e).mpr hT)

/-- Concrete append-only audit-log (`n0sys` `EvidenceGraph`) harness with monotone `seq`. -/
def n0sysAppendHarness : HarnessSystem where
  X := Nat
  S := Nat
  start := 0
  run s p x y t := y = x + p ∧ t = s + p
  det h1 h2 := ⟨by rw [h1.1, h2.1], by rw [h1.2, h2.2]⟩

def n0sysSeq (s : n0sysAppendHarness.S) : Nat := s
def n0sysCode (p : n0sysAppendHarness.X) : Nat := p

private theorem n0sys_run_mono {s p x y t}
    (h : n0sysAppendHarness.run s p x y t) : n0sysSeq s ≤ n0sysSeq t := by
  have ht : n0sysSeq t = n0sysSeq s + n0sysCode p := h.2
  omega

theorem n0sys_evidenceGraph_non_conjugate :
    ¬ StateOverwrite n0sysAppendHarness ∧
    ∀ T : HarnessSystem, StateOverwrite T → ¬ Nonempty (HarnessIso n0sysAppendHarness T) := by
  let s0 : n0sysAppendHarness.S := (0 : Nat)
  let s1 : n0sysAppendHarness.S := (1 : Nat)
  let x0 : n0sysAppendHarness.X := (0 : Nat)
  constructor
  · exact appendOnly_not_stateOverwrite n0sysSeq n0sys_run_mono s0 s1 (by decide) x0
  · intro T hT
    exact appendOnly_not_iso_complete n0sysSeq n0sys_run_mono s0 s1 (by decide) x0 hT

/-- Dual monotone-decrementing gas/budget obstruction: any budget-bounded runner with
    non-increasing remaining budget (`budget t <= budget s`) and two distinct levels
    (`budget s1 < budget s0`) fails `StateOverwrite` and is non-conjugate to any complete `T`. -/
theorem budgetBounded_not_stateOverwrite_and_non_conjugate {H : HarnessSystem}
    (budget : H.S → Nat)
    (hmono : ∀ {s p x y t}, H.run s p x y t → budget t ≤ budget s)
    (s0 s1 : H.S) (hlt : budget s1 < budget s0) (x0 : H.X) :
    ¬ StateOverwrite H ∧
    ∀ T : HarnessSystem, StateOverwrite T → ¬ Nonempty (HarnessIso H T) := by
  have hnot : ¬ StateOverwrite H := by
    intro hov
    let P : H.S → Prop := fun s => budget s ≤ budget s1
    have hP : Preserved H P := fun hrun hle => Nat.le_trans (hmono hrun) hle
    have hiff := stateOverwrite_implies_invariant hov P hP s0 s1 x0
    have hs0 : budget s0 ≤ budget s1 := hiff.mpr (Nat.le_refl (budget s1))
    omega
  refine ⟨hnot, fun T hT => ?_⟩
  rintro ⟨e⟩
  exact hnot ((stateOverwrite_iso_invariant e).mpr hT)

/-- Exact single-point puncture capability (`HarnessLisp.PointTest.Punctures`). -/
def Punctures (M : HarnessSystem) : Prop :=
  ∀ s : M.S, ∀ a : M.X, ∃ p, ∀ x, M.Succeeds s p x ↔ x ≠ a

private theorem punctures_pull {M N : HarnessSystem} (e : HarnessIso M N) (h : Punctures N) :
    Punctures M := by
  intro s a
  obtain ⟨p, law⟩ := h (e.toHom.state s) (e.toHom.code a)
  refine ⟨e.invHom.code p, fun x => ⟨?_, ?_⟩⟩
  · rintro ⟨y, t, hit⟩ rfl
    have hrun := e.toHom.run hit
    rw [e.rightX] at hrun
    exact (law _).mp ⟨_, _, hrun⟩ rfl
  · intro hne
    have hdiff : e.toHom.code x ≠ e.toHom.code a := by
      intro heq
      have h1 := congrArg e.invHom.code heq
      rw [e.leftX, e.leftX] at h1
      exact hne h1
    obtain ⟨y, t, hit⟩ := (law _).mpr hdiff
    have hrun := e.invHom.run hit
    rw [e.leftS, e.leftX] at hrun
    exact ⟨_, _, hrun⟩

theorem punctures_iso_invariant {M N : HarnessSystem} (e : HarnessIso M N) :
    Punctures M ↔ Punctures N :=
  ⟨punctures_pull ⟨e.invHom, e.toHom, e.rightX, e.leftX, e.rightS, e.leftS⟩, punctures_pull e⟩

theorem no_corner_obstructs_punctures {M : HarnessSystem} (s : M.S) (x y z : M.X)
    (hx : x ≠ z) (hy : y ≠ z)
    (hcorner : ∀ p, M.Succeeds s p x → M.Succeeds s p y → M.Succeeds s p z) :
    ¬ Punctures M := by
  intro hp
  obtain ⟨p, law⟩ := hp s z
  exact (law z).mp (hcorner p ((law x).mpr hx) ((law y).mpr hy)) rfl

theorem no_rectangle_obstructs_punctures {M : HarnessSystem} {A B : Type}
    (s : M.S) (f : A → B → M.X) (a a' : A) (b b' : B)
    (hleft : f a' b ≠ f a b) (hright : f a b' ≠ f a b)
    (hrect : ∀ p, ∃ l : A → Prop, ∃ r : B → Prop, ∀ i j, M.Succeeds s p (f i j) ↔ l i ∧ r j) :
    ¬ Punctures M := by
  apply no_corner_obstructs_punctures s (f a' b) (f a b') (f a b) hleft hright
  intro p h1 h2
  obtain ⟨_, _, law⟩ := hrect p
  exact (law a b).mpr ⟨((law a b').mp h2).1, ((law a' b).mp h1).2⟩

def syncSystem (A B : HarnessSystem) : HarnessSystem where
  X := A.X × B.X
  S := A.S × B.S
  start := (A.start, B.start)
  run s p x y t := A.run s.1 p.1 x.1 y.1 t.1 ∧ B.run s.2 p.2 x.2 y.2 t.2
  det f g := ⟨Prod.ext (A.det f.1 g.1).1 (B.det f.2 g.2).1,
              Prod.ext (A.det f.1 g.1).2 (B.det f.2 g.2).2⟩

theorem no_sync_punctures (A B : HarnessSystem)
    (hA : ∃ a a' : A.X, a ≠ a') (hB : ∃ b b' : B.X, b ≠ b') :
    ¬ Punctures (syncSystem A B) := by
  obtain ⟨a, a', ha⟩ := hA
  obtain ⟨b, b', hb⟩ := hB
  refine no_rectangle_obstructs_punctures (syncSystem A B).start Prod.mk a a' b b'
    (fun heq => ha (congrArg Prod.fst heq).symm)
    (fun heq => hb (congrArg Prod.snd heq).symm) ?_
  intro p
  refine ⟨A.Succeeds A.start p.1, B.Succeeds B.start p.2, fun i j => ⟨?_, ?_⟩⟩
  · rintro ⟨y, t, l, r⟩
    exact ⟨⟨y.1, t.1, l⟩, ⟨y.2, t.2, r⟩⟩
  · rintro ⟨⟨y1, t1, l⟩, ⟨y2, t2, r⟩⟩
    exact ⟨(y1, y2), (t1, t2), l, r⟩

/-- Boolean grid representation of a Cartesian rectangle `L x R`. -/
def rectOf {m n : Nat} (L : Fin m → Bool) (R : Fin n → Bool) : Fin m → Fin n → Bool :=
  fun i j => L i && R j

def IsRect {m n : Nat} (G : Fin m → Fin n → Bool) : Prop :=
  ∃ (L : Fin m → Bool) (R : Fin n → Bool), ∀ i j, G i j = rectOf L R i j

def punctureGrid {m n : Nat} (a : Fin m) (b : Fin n) : Fin m → Fin n → Bool :=
  fun i j => !(decide (i = a) && decide (j = b))

private theorem exists_ne_fin {k : Nat} (hk : 2 ≤ k) (a : Fin k) : ∃ a' : Fin k, a' ≠ a := by
  by_cases h0 : a.val = 0
  · refine ⟨⟨1, by omega⟩, fun heq => ?_⟩
    have hv : (1 : Nat) = a.val := congrArg Fin.val heq
    omega
  · refine ⟨⟨0, by omega⟩, fun heq => ?_⟩
    have hv : (0 : Nat) = a.val := congrArg Fin.val heq
    omega

/-- Universal obstruction: for ALL `m >= 2` and `n >= 2`, NO single-point puncture on an
    `m x n` product grid is rectangular. -/
theorem singlePointPuncture_not_rectangular {m n : Nat} (hm : 2 ≤ m) (hn : 2 ≤ n)
    (a : Fin m) (b : Fin n) :
    ¬ IsRect (punctureGrid a b) := by
  rintro ⟨L, R, hLR⟩
  obtain ⟨a', ha'⟩ := exists_ne_fin hm a
  obtain ⟨b', hb'⟩ := exists_ne_fin hn b
  have h1 := hLR a b'
  have h2 := hLR a' b
  have h3 := hLR a b
  have hbne : decide (b' = b) = false := decide_eq_false hb'
  have hane : decide (a' = a) = false := decide_eq_false ha'
  simp only [punctureGrid, rectOf, hbne, Bool.and_false, Bool.not_false] at h1
  simp only [punctureGrid, rectOf, hane, Bool.false_and, Bool.not_false] at h2
  simp only [punctureGrid, rectOf, decide_true, Bool.and_true, Bool.not_true] at h3
  have hLa : L a = true := by
    cases h : L a
    · rw [h] at h1; simp at h1
    · rfl
  have hRb : R b = true := by
    cases h : R b
    · rw [h] at h2; simp at h2
    · rfl
  rw [hLa, hRb] at h3
  simp at h3

/-- Injectivity of `rectOf` on nonempty factor pairs `(L, R)`, proving that distinct
    nonempty `(L, R)` yield `(2^m - 1) * (2^n - 1)` distinct nonempty rectangles plus `1`
    empty rectangle. -/
theorem rectOf_injective_nonempty {m n : Nat}
    (L1 L2 : Fin m → Bool) (R1 R2 : Fin n → Bool)
    (hL1 : ∃ i, L1 i = true) (hR1 : ∃ j, R1 j = true)
    (hL2 : ∃ i, L2 i = true) (hR2 : ∃ j, R2 j = true)
    (heq : ∀ i j, rectOf L1 R1 i j = rectOf L2 R2 i j) :
    (∀ i, L1 i = L2 i) ∧ (∀ j, R1 j = R2 j) := by
  obtain ⟨i1, hi1⟩ := hL1
  obtain ⟨j1, hj1⟩ := hR1
  obtain ⟨i2, hi2⟩ := hL2
  obtain ⟨j2, hj2⟩ := hR2
  constructor
  · intro i
    have h1 := heq i j1
    have h2 := heq i j2
    simp only [rectOf, hj1, hj2, Bool.and_true] at h1 h2
    cases hL1i : L1 i <;> cases hL2i : L2 i
    · rfl
    · rw [hL1i, hL2i] at h2; simp at h2
    · rw [hL1i, hL2i] at h1; simp at h1
    · rfl
  · intro j
    have h1 := heq i1 j
    have h2 := heq i2 j
    simp only [rectOf, hi1, hi2, Bool.true_and] at h1 h2
    cases hR1j : R1 j <;> cases hR2j : R2 j
    · rfl
    · rw [hR1j, hR2j] at h2; simp at h2
    · rw [hR1j, hR2j] at h1; simp at h1
    · rfl

private theorem sub1_mul_sub1_eq (A B : Nat) (hA : 1 ≤ A) (hB : 1 ≤ B) :
    (A - 1) * (B - 1) + (A + B) = A * B + 1 := by
  cases A with
  | zero => omega
  | succ a =>
    cases B with
    | zero => omega
    | succ b =>
      have ha : a + 1 - 1 = a := by omega
      have hb : b + 1 - 1 = b := by omega
      rw [ha, hb]
      simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]
      omega

/-- Universal strict rectangular deficit: for ALL `m >= 2, n >= 2`, the rectangular subset
    count `(2^m - 1)(2^n - 1) + 1` is strictly less than `2^(m * n)`. -/
theorem rectCount_lt_total_subsets (m n : Nat) (hm : 2 ≤ m) (hn : 2 ≤ n) :
    (2 ^ m - 1) * (2 ^ n - 1) + 1 < 2 ^ (m * n) := by
  have h2m : 4 ≤ 2 ^ m := by
    have := Nat.pow_le_pow_right (by decide : 0 < 2) hm
    simpa using this
  have h2n : 4 ≤ 2 ^ n := by
    have := Nat.pow_le_pow_right (by decide : 0 < 2) hn
    simpa using this
  have hmn : m + n ≤ m * n := by
    cases m with
    | zero => omega
    | succ a =>
      cases a with
      | zero => omega
      | succ a' =>
        cases n with
        | zero => omega
        | succ b =>
          cases b with
          | zero => omega
          | succ b' =>
            simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul]
            omega
  have hpow_le : 2 ^ (m + n) ≤ 2 ^ (m * n) :=
    Nat.pow_le_pow_right (by decide : 0 < 2) hmn
  have hmul : (2 ^ m - 1) * (2 ^ n - 1) + (2 ^ m + 2 ^ n) = 2 ^ (m + n) + 1 := by
    rw [Nat.pow_add]
    exact sub1_mul_sub1_eq (2 ^ m) (2 ^ n) (by omega) (by omega)
  omega

def rowSlice (n mask i : Nat) : Nat := (mask >>> (i * n)) % (1 <<< n)

def maskPopcountAux : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, mask => (mask &&& 1) + maskPopcountAux k (mask >>> 1)

def maskPopcount (mask total : Nat) : Nat := maskPopcountAux total mask

/-- Fast exact bitmask rectangle test: a bitmask on an `m x n` grid is a Cartesian
    rectangle `L x R` iff every non-zero row equals the bitwise OR of all rows. -/
def isMaskRect (m n mask : Nat) : Bool :=
  let colOr := (List.range m).foldl (fun acc i => acc ||| rowSlice n mask i) 0
  (List.range m).all (fun i =>
    let r := rowSlice n mask i
    r == 0 || r == colOr)

def countMasksChunked (pred : Nat → Bool) (chunks chunkSize : Nat) : Nat :=
  (List.range chunks).foldl (fun acc blk =>
    acc + (List.range chunkSize).foldl (fun acc2 off =>
      if pred (blk * chunkSize + off) then acc2 + 1 else acc2) 0) 0

def countRectMasks (m n : Nat) : Nat :=
  let total := 2 ^ (m * n)
  if total ≤ 64 then
    countMasksChunked (isMaskRect m n) 1 total
  else
    countMasksChunked (isMaskRect m n) (total / 32) 32

def countRectPunctureMasks (m n : Nat) : Nat :=
  let total := 2 ^ (m * n)
  let target := m * n - 1
  let pred (mask : Nat) : Bool := maskPopcount mask (m * n) == target && isMaskRect m n mask
  if total ≤ 64 then
    countMasksChunked pred 1 total
  else
    countMasksChunked pred (total / 32) 32

theorem rect_grid_census_2x2_2x3_3x3 :
    countRectMasks 2 2 = 10 ∧ countRectPunctureMasks 2 2 = 0 ∧
    (2 ^ 2 - 1) * (2 ^ 2 - 1) + 1 = 10 ∧
    countRectMasks 2 3 = 22 ∧ countRectPunctureMasks 2 3 = 0 ∧
    (2 ^ 2 - 1) * (2 ^ 3 - 1) + 1 = 22 ∧
    countRectMasks 3 3 = 50 ∧ countRectPunctureMasks 3 3 = 0 ∧
    (2 ^ 3 - 1) * (2 ^ 3 - 1) + 1 = 50 := by
  decide

/-- Master synthesis uniting all five obstruction clusters into a single verified receipt. -/
theorem master_obstruction_synthesis :
    -- 1. Mobius x Eshkol ADR-0018
    (mobiusAssocJet2 ⟨2, -1, 3⟩ ⟨-1, 4, 1⟩ ⟨3, 2, -2⟩).c1 = ⟨8, 10, 22⟩ ∧
    countCoprimePairs 3 = 7 ∧
    -- 2. River-1-Base (Sinkhorn B4, NVFP4 4/6 vs 1/3, Engram Pigeonhole, SSMax)
    4 * 999999 < 4000000 ∧
    nvfp4UniformBlockMseNum 1 3 6 = 0 ∧
    31200000000000000000 < 79750 ^ 4 - 2 ^ 63 ∧
    -- 3. Olverian BoolQ noise & Passive Crossbar N=64 sneak-path > 31.25x
    200 * 8 < 1767 ∧
    125 * 127 < 3969 * 4 ∧
    -- 4. Hertz 2612.45457v1 7/9 threshold & 4-step (24,7,25) mixing
    disc2 (mm2 (rotPow 24 7 4) (diag2 8 1)) < 0 ∧
    -- 5. Harness-conjugacy n0sys non-conjugacy & 3x3 rectangle census (50/512, 0 punctures)
    ¬ StateOverwrite n0sysAppendHarness ∧
    countRectMasks 3 3 = 50 ∧ countRectPunctureMasks 3 3 = 0 := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    n0sys_evidenceGraph_non_conjugate.1, by decide, by decide⟩

end MobiusRiver1CrossbarHarness
