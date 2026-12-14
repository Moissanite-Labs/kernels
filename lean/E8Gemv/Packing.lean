/-
SPDX-License-Identifier: Apache-2.0
An unsigned word denotes its little-endian bit stream, with zeros above
its highest set bit. The first n bits and the remaining bits are specified
by low and shr. They are constructed here because the Init div/mod
decomposition uses propext. The laws below also characterize them uniquely.
-/
import E8Gemv.Arithmetic

namespace E8Gemv

def peel : Nat → Nat × Nat
  | 0 => (0, 0)
  | 1 => (1, 0)
  | x+2 => ((peel x).1, (peel x).2 + 1)

theorem peel_spec (x : Nat) : (peel x).1 < 2 ∧ (peel x).1 + 2 * (peel x).2 = x := by
  induction x using peel.induct with
  | case1 => exact ⟨Nat.zero_lt_succ 1, rfl⟩
  | case2 => exact ⟨Nat.lt_succ_self 1, rfl⟩
  | case3 x ih =>
    refine ⟨ih.1, ?_⟩
    change (peel x).1 + 2 * ((peel x).2 + 1) = x + 2
    rw [Nat.mul_succ, ← Nat.add_assoc, ih.2]

def shr : Nat → Nat → Nat
  | 0, x => x
  | n+1, x => shr n (peel x).2

def low : Nat → Nat → Nat
  | 0, _ => 0
  | n+1, x => (peel x).1 + 2 * low n (peel x).2

theorem extend_bound {d r x y : Nat} (hd : d < r) (hx : x < y) : d + r*x < r*y := by
  have h := Nat.mul_le_mul_left r hx
  change r * (x + 1) ≤ r * y at h
  rw [Nat.mul_succ, Nat.add_comm (r*x)] at h
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_right hd (r*x)) h

theorem low_bound (n x : Nat) : low n x < 2^n := by
  induction n generalizing x with
  | zero => exact Nat.zero_lt_succ 0
  | succ n ih =>
    rw [Nat.pow_succ, Nat.mul_comm (2^n) 2]
    exact extend_bound (peel_spec x).1 (ih _)

theorem join_bits (n x : Nat) : low n x + 2^n * shr n x = x := by
  induction n generalizing x with
  | zero =>
    change 0 + 1*x = x
    rw [Nat.one_mul, Nat.zero_add]
  | succ n ih =>
    rw [low, shr, Nat.pow_succ, Nat.mul_comm (2^n) 2, nat_mul_assoc_af, Nat.add_assoc,
      ← Nat.mul_add, ih, (peel_spec x).2]

theorem split_bits {n lo hi : Nat} (h : lo < 2^n) :
    low n (lo + 2^n * hi) = lo ∧ shr n (lo + 2^n * hi) = hi := by
  let w := lo + 2^n * hi
  have e : low n w + 2^n * shr n w = lo + 2^n * hi := join_bits n w
  have t : shr n w = hi := by
    apply Nat.le_antisymm
    · apply Nat.le_of_not_lt
      intro h'
      have a := Nat.lt_of_lt_of_le (extend_bound h h') (Nat.le_add_left (2^n * shr n w) (low n w))
      exact Nat.lt_irrefl _ (e ▸ a : lo + 2^n * hi < lo + 2^n * hi)
    · apply Nat.le_of_not_lt
      intro h'
      have a := Nat.lt_of_lt_of_le (extend_bound (low_bound n w) h') (Nat.le_add_left (2^n * hi) lo)
      rw [e] at a
      exact Nat.lt_irrefl _ a
  refine ⟨?_, t⟩
  rw [t] at e
  have eq := congrArg (fun v => v - 2^n * hi) e
  change low n w + 2^n * hi - 2^n * hi = lo + 2^n * hi - 2^n * hi at eq
  rw [nat_add_sub_cancel_af, nat_add_sub_cancel_af] at eq
  exact eq

theorem shr_add (n m x : Nat) : shr (n+m) x = shr m (shr n x) := by
  induction n generalizing x with
  | zero => rw [Nat.zero_add]; rfl
  | succ n ih => rw [Nat.succ_add, shr, shr, ih]

theorem low_add (n m x : Nat) : low (n+m) x = low n x + 2^n * low m (shr n x) := by
  induction n generalizing x with
  | zero =>
    change low (0+m) x = 0 + 1 * low m x
    rw [Nat.zero_add, Nat.zero_add, Nat.one_mul]
  | succ n ih =>
    rw [Nat.succ_add, low, ih, low, shr, Nat.pow_succ, Nat.mul_comm (2^n) 2,
      nat_mul_assoc_af, Nat.mul_add, Nat.add_assoc]

theorem low_nested (n m x : Nat) : low n (low (n+m) x) = low n x := by
  rw [low_add]
  exact (split_bits (low_bound n x)).1

/-- A window with room for all w bits cannot change a shift-and-mask. -/
theorem slice_window (b s w spare x : Nat) :
    low w (shr s (low (s + (w + spare)) (shr b x))) = low w (shr (b+s) x) := by
  rw [low_add s, (split_bits (low_bound s (shr b x))).2, low_nested, shr_add]

def pack {n : Nat} (w : Nat) (ids : Fin n → Nat) : Nat :=
  match n with
  | 0 => 0
  | m+1 => ids ⟨0, Nat.zero_lt_succ m⟩ + 2^w * pack w (fun i : Fin m => ids i.succ)

def Valid {n : Nat} (count : Nat) (ids : Fin n → Nat) : Prop := ∀ i, ids i < count

theorem pack_bound {w n : Nat} {ids : Fin n → Nat} (h : Valid (2^w) ids) :
    pack w ids < 2^(w*n) := by
  induction n with
  | zero => exact Nat.zero_lt_succ 0
  | succ n ih =>
    have p (a b : Nat) : 2^(a+b) = 2^a * 2^b := by
      induction b with
      | zero => exact (Nat.mul_one _).symm
      | succ b hb => rw [Nat.add_succ, Nat.pow_succ, hb, Nat.pow_succ 2 b, nat_mul_assoc_af]
    rw [Nat.mul_succ, Nat.add_comm (w*n) w, p]
    exact extend_bound (h _) (ih (ids := fun i => ids i.succ) (fun i => h i.succ))

theorem unpack {w n : Nat} {ids : Fin n → Nat} (h : Valid (2^w) ids) (i : Fin n) :
    low w (shr (w*i.val) (pack w ids)) = ids i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    have step := split_bits (hi := pack w (fun i : Fin n => ids i.succ))
      (h ⟨0, Nat.zero_lt_succ n⟩)
    rcases i with ⟨j, hj⟩
    cases j with
    | zero => exact step.1
    | succ j =>
      change low w (shr (w*(j+1)) (pack w ids)) = _
      rw [Nat.mul_succ, Nat.add_comm, shr_add, pack, step.2]
      exact ih (ids := fun i => ids i.succ) (fun i => h i.succ)
        ⟨j, Nat.lt_of_succ_lt_succ hj⟩

end E8Gemv
