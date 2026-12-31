/-
SPDX-License-Identifier: Apache-2.0
One row is a sequence of chunks of eight ranks, each with eight coordinates.
Integers here denote numerators. The common GEMV denominator is 256 * 32.
-/
import E8Gemv.Arithmetic

namespace E8Gemv

def total {n : Nat} (f : Fin n → Int) : Int :=
  match n with
  | 0 => 0
  | m + 1 => f ⟨0, Nat.zero_lt_succ m⟩ + total (fun i : Fin m => f i.succ)

theorem total_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    total f = total g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold total
    rw [h _, ih (f := fun i => f i.succ) (g := fun i => g i.succ) (fun i => h i.succ)]

theorem total_add {n : Nat} (f g : Fin n → Int) :
    total (fun i => f i + g i) = total f + total g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold total
    rw [ih (fun i => f i.succ) (fun i => g i.succ), zadd_four_swap]

theorem total_scale {n : Nat} (s : Int) (f : Fin n → Int) :
    total (fun i => s * f i) = s * total f := by
  induction n with
  | zero => exact (zmul_zero s).symm
  | succ n ih =>
    unfold total
    rw [ih (fun i => f i.succ), zmul_add]

theorem total_zero (n : Nat) : total (fun _ : Fin n => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold total
    rw [ih, zzero_add]

theorem total_next {n : Nat} (f : Fin (n+1) → Int) :
    total f = f ⟨0,Nat.zero_lt_succ n⟩ + total (fun i : Fin n => f i.succ) := rfl

theorem total_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    total (fun i => total (fun j => f i j)) = total (fun j => total (fun i => f i j)) := by
  induction m with
  | zero =>
    have h : total (fun j : Fin n => total (fun i : Fin 0 => f i j)) =
        total (fun _ : Fin n => 0) := total_congr (fun _ => rfl)
    rw [h, total_zero]; rfl
  | succ m ih =>
    rw [total_next]
    rw [ih (fun i j => f i.succ j), ← total_add]
    apply total_congr
    intro j
    exact (total_next (fun i => f i j)).symm

abbrev Row (n : Nat) := Fin n → Fin 8 → Fin 8 → Int

def dot {n : Nat} (w x : Row n) : Int :=
  total (fun k => total (fun i => total (fun j => w k i j * x k i j)))

def ix (n : Nat) (h : Nat.ble (n+1) 8 = true) : Fin 8 := ⟨n,Nat.le_of_ble_eq_true h⟩

def lo4 (f : Fin 8 → Int) := (f (ix 0 rfl) + f (ix 1 rfl)) + (f (ix 2 rfl) + f (ix 3 rfl))
def hi4 (f : Fin 8 → Int) := (f (ix 4 rfl) + f (ix 5 rfl)) + (f (ix 6 rfl) + f (ix 7 rfl))

/-- Reduce adjacent pairs and groups of four as in maddubs/madd or dpbusd. -/
theorem reduce8 (f : Fin 8 → Int) : lo4 f + hi4 f = total f := by
  change ((f (ix 0 rfl) + f (ix 1 rfl)) + (f (ix 2 rfl) + f (ix 3 rfl))) +
      ((f (ix 4 rfl) + f (ix 5 rfl)) + (f (ix 6 rfl) + f (ix 7 rfl))) =
    f (ix 0 rfl) + (f (ix 1 rfl) + (f (ix 2 rfl) + (f (ix 3 rfl) +
      (f (ix 4 rfl) + (f (ix 5 rfl) + (f (ix 6 rfl) + (f (ix 7 rfl) + 0)))))))
  rw [zadd_zero]
  repeat rw [zadd_assoc]

/-- A lane receives alternating chunks across two dependency chains. The
pair records the even and odd contributions separately, including an
unpaired final chunk on the even chain when the length is odd. -/
def alternating {n : Nat} (f : Fin n → Int) : Int × Int :=
  match n with
  | 0 => (0,0)
  | m+1 =>
    let rest := alternating (fun i : Fin m => f i.succ)
    (f ⟨0,Nat.zero_lt_succ m⟩ + rest.2, rest.1)

def merged {n : Nat} (f : Fin n → Int) := (alternating f).1 + (alternating f).2

theorem merged_total {n : Nat} (f : Fin n → Int) : merged f = total f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    let z : Fin (n+1) := ⟨0,Nat.zero_lt_succ n⟩
    let t := fun i : Fin n => f i.succ
    change (f z + (alternating t).2) + (alternating t).1 = f z + total t
    rw [zadd_assoc, zadd_comm (alternating t).2]
    exact congrArg (fun a => f z + a) (ih t)

/-- Sixteen lanes, each reduced across chunks before horizontal summation. -/
def simd {n : Nat} (w x : Row n) : Int :=
  total (fun i =>
    merged (fun k => lo4 (fun j => w k i j * x k i j)) +
    merged (fun k => hi4 (fun j => w k i j * x k i j)))

theorem simd_dot {n : Nat} (w x : Row n) : simd w x = dot w x := by
  unfold simd dot
  rw [total_swap (fun k i => total (fun j => w k i j * x k i j))]
  apply total_congr
  intro i
  rw [merged_total, merged_total, ← total_add]
  apply total_congr
  intro k
  exact reduce8 _

def rowSum {n : Nat} (x : Row n) : Int :=
  total (fun k => total (fun i => total (fun j => x k i j)))

def biased {n : Nat} (b : Int) (w : Row n) : Row n := fun k i j => w k i j + b
def scaled {n : Nat} (s : Int) (w : Row n) : Row n := fun k i j => s * w k i j

theorem row_bias {n : Nat} (b : Int) (w x : Row n) :
    dot (biased b w) x = dot w x + b * rowSum x := by
  unfold dot rowSum biased
  rw [← total_scale, ← total_add]
  apply total_congr
  intro k
  rw [← total_scale, ← total_add]
  apply total_congr
  intro i
  rw [← total_scale, ← total_add]
  apply total_congr
  intro j
  exact zadd_mul _ _ _

theorem row_scale {n : Nat} (s : Int) (w x : Row n) :
    dot (scaled s w) x = s * dot w x := by
  unfold dot scaled
  rw [← total_scale]
  apply total_congr
  intro k
  rw [← total_scale]
  apply total_congr
  intro i
  rw [← total_scale]
  apply total_congr
  intro j
  exact zmul_assoc _ _ _

theorem corrected_dot {n : Nat} (s b : Int) (w x : Row n) :
    s * (simd (biased b w) x - b * rowSum x) = dot (scaled s w) x := by
  rw [simd_dot, row_bias, zadd_sub_cancel, row_scale]

end E8Gemv
