/-
Pure-Init Lean 4.37.1 formalization (zero Mathlib, zero Std, zero sorry,
zero native_decide, zero ofReduceBool, zero set_option overrides).

Universal theorems plus concrete counterexample witnesses for hash-modulus
collision collapse, gated-projection orthogonality loss, partial-HE limb
rounding sign flip, multiparty intersection obstruction, and weighted
average dominance. All statements are over Int / Nat / List Int.
-/

namespace EngramNvflareHashHEBounds

-- ============================================================================
-- E1: shared-scalar modulus collision collapse
-- ============================================================================

-- Forward direction (universal): equal scalars give equal residues mod every p.
theorem e1_shared_scalar_forward (x y : Int) (ps : List Int) (h : x = y) :
    ps.all (fun p => decide (x % p = y % p)) = true := by
  subst h
  apply List.all_eq_true.mpr
  intro p hp
  simp

-- CRT injectivity witness: coprime moduli 3 and 5 (product 15). For all
-- u,v in [0,15), equal residues mod 3 and mod 5 force u = v.
theorem e1_crt_witness :
    (List.range 15).all (fun u => (List.range 15).all (fun v =>
      (! (decide (u % 3 = v % 3 ∧ u % 5 = v % 5))) || (decide (u = v)))) = true := by
  decide

-- Strict separation witness: distinct scalars can share one residue yet differ on another.
theorem e1_residue_collision_witness : (1 % 3 = 4 % 3) ∧ (1 % 5 ≠ 4 % 5) := by
  decide

-- ============================================================================
-- E5/E6: gated-projection (XSA) orthogonality loss
-- ============================================================================

def dot2i (a b : Int × Int) : Int := a.1 * b.1 + a.2 * b.2

-- Denominator-cleared projection: projClear v y = (v.v)*y - v*(v.y) = (v.v)*(Q y)
-- where Q = I - v v^T/(v.v). Clearing the positive denominator (v.v) keeps Int.
def projClear (v y : Int × Int) : Int × Int :=
  (dot2i v v * y.1 - v.1 * dot2i v y, dot2i v v * y.2 - v.2 * dot2i v y)

-- Universal: the projection annihilates v itself (Q v = 0), for ALL v.
theorem e5_projector_annihilates_v (v : Int × Int) : projClear v v = (0, 0) := by
  unfold projClear dot2i
  have h1 : (v.1 * v.1 + v.2 * v.2) * v.1 = v.1 * (v.1 * v.1 + v.2 * v.2) := Int.mul_comm _ _
  have h2 : (v.1 * v.1 + v.2 * v.2) * v.2 = v.2 * (v.1 * v.1 + v.2 * v.2) := Int.mul_comm _ _
  rw [h1, h2]
  simp

-- Witness: the projection is orthogonal to v (v . (Q y) = 0) on a concrete case.
theorem e5_projector_orthogonal_witness : dot2i (4, 0) (projClear (4, 0) (3, 2)) = 0 := by
  decide

-- Witness: two distinct contexts collide after projection (expressiveness loss).
theorem e5_collision_witness : projClear (4, 0) (3, 2) = projClear (4, 0) (2, 2) := by
  decide

theorem e5_distinct_before_projection : (3, 2) ≠ (2, 2) := by
  decide

-- E6 witness: output projection can destroy orthogonality.
-- v=(1,0), z=(0,1): v.z = 0 but v.(W z) = 1 for W=[[1,1],[0,1]].
def matVec (W : Int × Int × Int × Int) (z : Int × Int) : Int × Int :=
  (W.1 * z.1 + W.2.1 * z.2, W.2.2.1 * z.1 + W.2.2.2 * z.2)

theorem e6_orthogonality_destroyed :
    dot2i (1, 0) (0, 1) = 0 ∧ dot2i (1, 0) (matVec (1, 1, 0, 1) (0, 1)) = 1 := by
  decide

-- ============================================================================
-- F4: partial-HE limb-splitting half-scale rounding sign flip
-- ============================================================================

-- combine(g,h)=g*B+h; split(d) picks g=round(d/B), h=d-g*B.
-- At the exact half-scale boundary d/B = 3/2 (B = 2*Bh even, d = 3*Bh), the two
-- candidate limbs have OPPOSITE signs and equal magnitude: floor (g=1) gives
-- remainder d-B = +Bh, round-half-to-even (g=2) gives remainder d-2B = -Bh.
-- Universal over the half-scale Bh > 0.
theorem f4_sign_flip (Bh : Int) (hBh : 0 < Bh) :
    (3 * Bh - 2 * Bh = Bh) ∧ (3 * Bh - 2 * (2 * Bh) = -Bh) ∧
    (0 < 3 * Bh - 2 * Bh) ∧ (3 * Bh - 2 * (2 * Bh) < 0) ∧
    (3 * Bh - 2 * Bh = -(3 * Bh - 2 * (2 * Bh))) := by
  omega

-- ============================================================================
-- F2/F3: multiparty intersection obstruction (pairwise vs global)
-- ============================================================================

def inter (a b : List Int) : List Int := a.filter (fun x => decide (x ∈ b))

-- Universal: membership in an intersection is membership in both.
theorem f2_inter_mem_iff (a b : List Int) (x : Int) : x ∈ inter a b ↔ x ∈ a ∧ x ∈ b := by
  unfold inter
  simp

-- Universal monotonicity: intersecting with more sets only shrinks the result.
theorem f3_inter_monotone (a b c : List Int) (x : Int) (h : x ∈ inter (inter a b) c) : x ∈ inter a b := by
  rw [f2_inter_mem_iff] at h
  exact h.1

-- Four-site witness: global intersection empty, but a partial intersection is not.
def siteA : List Int := [1, 2, 3]
def siteB : List Int := [30, 31, 32, 33]
def siteC : List Int := [30, 21, 22, 23, 24]
def siteD : List Int := [30, 40, 50, 60, 70, 80]

theorem f2_global_empty : inter (inter (inter siteA siteB) siteC) siteD = [] := by
  decide

theorem f2_partial_nonempty : inter (inter siteB siteC) siteD = [30] := by
  decide

-- ============================================================================
-- F6: weighted-average single-client dominance (universal over Nat weights)
-- ============================================================================

-- Byzantine share s = wb/(wb+H) with H = total honest weight. Cross-multiplied
-- (positive denominator): if H <= wb then s >= 1/2, i.e. wb+H <= 2*wb.
theorem f6_byzantine_share_ge_half (wb H : Nat) (h : H ≤ wb) : wb + H ≤ 2 * wb := by
  omega

-- Honest share H/(wb+H) <= 1/2 under the same condition: 2*H <= wb+H.
theorem f6_honest_share_le_half (wb H : Nat) (h : H ≤ wb) : 2 * H ≤ wb + H := by
  omega

-- Strict dominance: if H < wb then the honest share is strictly below 1/2.
theorem f6_strict_dominance (wb H : Nat) (h : H < wb) : 2 * H < wb + H := by
  omega

-- Threshold characterization (converse): the cross-multiplied half condition
-- wb+H <= 2*wb holds IF AND ONLY IF wb >= H. This direction: condition implies wb >= H.
theorem f6_dominance_threshold (wb H : Nat) (h : wb + H ≤ 2 * wb) : H ≤ wb := by
  omega

end EngramNvflareHashHEBounds
