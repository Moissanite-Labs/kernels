/-
SPDX-License-Identifier: Apache-2.0
Pure Init. The theorem is parametric in the signed doubled-coordinate LUT,
scale ticks, activation ticks and distinct COO replacements. The conclusion
is integer numerator equality for the common dyadic denominator 8192.
-/
import E8Gemv.Shuffle
import E8Gemv.Sparse

namespace E8Gemv

abbrev Book := Nat → Fin 8 → Int
abbrev Ranks (n : Nat) := Fin n → Fin 8 → Nat

def decode {n : Nat} (table : Book) (ids : Ranks n) : Row n :=
  fun k i j => table (ids k i) j

def fused {n : Nat} (w : Nat) (s : Nat → Lane) (b scale : Int)
    (table : Book) (words : Fin n → Nat) (x : Row n) (es : Escapes n) : Int :=
  let y := decode table (fun k => lookup w s (words k))
  scale * (simd (biased b y) x - b * rowSum x) + correction (scaled scale y) x es

def oracle {n : Nat} (scale : Int) (table : Book) (ids : Ranks n)
    (x : Row n) (es : Escapes n) : Int :=
  dot (overwrite (scaled scale (decode table ids)) es) x

theorem dot_congr {n : Nat} {u v : Row n} (h : ∀ k i j, u k i j = v k i j) (x : Row n) :
    dot u x = dot v x := by
  unfold dot
  apply total_congr
  intro k
  apply total_congr
  intro i
  apply total_congr
  intro j
  rw [h]

theorem correction_congr {n : Nat} {u v : Row n} (h : ∀ k i j, u k i j = v k i j)
    (x : Row n) (es : Escapes n) : correction u x es = correction v x es := by
  induction es with
  | nil => rfl
  | cons item es ih =>
    rcases item with ⟨p,value⟩
    rw [correction, correction, ih]
    unfold get
    rw [h]

/-- Bias 8 models unsigned byte weights. Bias 0 gives signed word products. -/
theorem fused_exact {n w count : Nat} {s : Nat → Lane} (hs : Schedule w s)
    (hc : count ≤ 2^w) (b scale : Int) (table : Book) {ids : Ranks n}
    (hi : ∀ k, Valid count (ids k)) (x : Row n) {es : Escapes n} (he : Unique es) :
    fused w s b scale table (fun k => pack w (ids k)) x es = oracle scale table ids x es := by
  have h : ∀ k i j,
      scaled scale (decode table (fun t => lookup w s (pack w (ids t)))) k i j =
      scaled scale (decode table ids) k i j := by
    intro k i j
    dsimp only [scaled, decode]
    rw [schedule_unpack hs hc (hi k)]
  dsimp only [fused, oracle]
  rw [corrected_dot, dot_congr h, correction_congr h, coo _ _ he]

theorem e12_gemv {n : Nat} (b scale : Int) (table : Book) {ids : Ranks n}
    (hi : ∀ k, Valid 3985 (ids k)) (x : Row n) {es : Escapes n} (he : Unique es) :
    fused 12 lane12 b scale table (fun k => pack 12 (ids k)) x es = oracle scale table ids x es ∧
    fused 12 pair12 b scale table (fun k => pack 12 (ids k)) x es = oracle scale table ids x es :=
  ⟨fused_exact schedule12 (Nat.le_of_ble_eq_true rfl) b scale table hi x he,
   fused_exact schedulePair12 (Nat.le_of_ble_eq_true rfl) b scale table hi x he⟩

theorem e15_gemv {n : Nat} (b scale : Int) (table : Book) {ids : Ranks n}
    (hi : ∀ k, Valid 31361 (ids k)) (x : Row n) {es : Escapes n} (he : Unique es) :
    fused 15 lane15 b scale table (fun k => pack 15 (ids k)) x es = oracle scale table ids x es ∧
    fused 15 pair15 b scale table (fun k => pack 15 (ids k)) x es = oracle scale table ids x es :=
  ⟨fused_exact schedule15 (Nat.le_of_ble_eq_true rfl) b scale table hi x he,
   fused_exact schedulePair15 (Nat.le_of_ble_eq_true rfl) b scale table hi x he⟩

/-- Worst-case magnitude budgets using the C limits. In order these cover
the saturating byte-product pair, the full biased byte reduction, one
signed-word accumulator between widenings, and the entire wide row plus
all COO deltas in binary64. The final bound allows a replacement at every
coordinate and charges both the original product and its cancellation. -/
theorem budgets {k terms : Nat} (hk : k ≤ 65536) (ht : terms ≤ 4096) :
    2 * (16 * 128) < 2^15 ∧
    k * (16 * 128) < 2^31 ∧
    terms * (8 * 32768) < 2^31 ∧
    k * ((2 * 8 * 20000 + 1048576) * 32768) < 2^53 := by
  have bound {n m : Nat} (h : n ≤ m) (a b : Nat)
      (t : Nat.ble (m*a+1) b = true) : n*a < b :=
    Nat.le_trans (Nat.succ_le_succ (Nat.mul_le_mul_right _ h)) (Nat.le_of_ble_eq_true t)
  exact ⟨Nat.le_of_ble_eq_true rfl, bound hk _ _ rfl, bound ht _ _ rfl, bound hk _ _ rfl⟩

end E8Gemv
