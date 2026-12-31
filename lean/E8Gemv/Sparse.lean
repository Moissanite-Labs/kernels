/-
SPDX-License-Identifier: Apache-2.0
COO positions within a row are split into chunk, codeword and coordinate.
Unique positions suffice for the sparse correction identity, in any order.
-/
import E8Gemv.Dot

namespace E8Gemv

abbrev Pos (n : Nat) := Fin n × Fin 8 × Fin 8
abbrev Escapes (n : Nat) := List (Pos n × Int)

def get {n : Nat} (w : Row n) (p : Pos n) := w p.1 p.2.1 p.2.2

def assign {n : Nat} {α : Type} (p : Fin n) (old new : Fin n → α) (i : Fin n) : α :=
  if Nat.beq p.val i.val then new i else old i

def replace {n : Nat} (w : Row n) (p : Pos n) (v : Int) : Row n :=
  assign p.1 w (fun k => assign p.2.1 (w k) (fun i =>
    assign p.2.2 (w k i) (fun _ => v)))

theorem assign_total {n : Nat} {α : Type} (f : Fin n → α → Int)
    (p : Fin n) (old new : Fin n → α) :
    total (fun i => f i (assign p old new i)) =
    total (fun i => f i (old i)) + (f p (new p) - f p (old p)) := by
  induction n with
  | zero => exact Fin.elim0 p
  | succ n ih =>
    rcases p with ⟨j,hj⟩
    rw [total_next, total_next (fun i => f i (old i))]
    cases j with
    | zero =>
      let z : Fin (n+1) := ⟨0,Nat.zero_lt_succ n⟩
      change f z (new z) + total (fun i : Fin n => f i.succ (old i.succ)) =
        f z (old z) + total (fun i : Fin n => f i.succ (old i.succ)) + (f z (new z) - f z (old z))
      rw [zadd_comm (f z (old z)), zadd_assoc, zadd_comm (f z (old z)),
        zsub_eq_add_neg, zadd_assoc, zadd_comm (-f z (old z)), zadd_neg_self, zadd_zero, zadd_comm]
    | succ j =>
      let q : Fin n := ⟨j,Nat.lt_of_succ_lt_succ hj⟩
      rw [zadd_assoc]
      exact congrArg (fun r => f ⟨0,Nat.zero_lt_succ n⟩ (old ⟨0,Nat.zero_lt_succ n⟩) + r)
        (ih (fun i => f i.succ) q (fun i => old i.succ) (fun i => new i.succ))

theorem diff {a b : Int} : a + b - a = b := by
  rw [zadd_comm, zadd_sub_cancel]

theorem one_escape {n : Nat} (w x : Row n) (p : Pos n) (v : Int) :
    dot (replace w p v) x = dot w x + (v - get w p) * get x p := by
  unfold dot replace get
  rw [assign_total (α := Fin 8 → Fin 8 → Int) (fun k r => total (fun i => total (fun j => r i j * x k i j))),
      assign_total (α := Fin 8 → Int) (fun i r => total (fun j => r j * x p.1 i j)), diff,
      assign_total (α := Int) (fun j a => a * x p.1 p.2.1 j), diff, zsub_mul]

def Apart {n : Nat} (p q : Pos n) : Prop :=
  Nat.beq p.1.val q.1.val = false ∨ Nat.beq p.2.1.val q.2.1.val = false ∨
  Nat.beq p.2.2.val q.2.2.val = false

def Miss {n : Nat} (q : Pos n) : Escapes n → Prop
  | [] => True
  | (p,_)::es => Apart p q ∧ Miss q es

def Unique {n : Nat} : Escapes n → Prop
  | [] => True
  | (p,_)::es => Miss p es ∧ Unique es

def overwrite {n : Nat} (w : Row n) : Escapes n → Row n
  | [] => w
  | (p,v)::es => replace (overwrite w es) p v

def correction {n : Nat} (w x : Row n) : Escapes n → Int
  | [] => 0
  | (p,v)::es => correction w x es + (v - get w p) * get x p

theorem outside {n : Nat} (w : Row n) {p q : Pos n} (h : Apart p q) (v : Int) :
    get (replace w p v) q = get w q := by
  unfold get replace assign
  cases a : Nat.beq p.1.val q.1.val with
  | false => rfl
  | true =>
    change (assign p.2.1 (w q.1) (fun i => assign p.2.2 (w q.1 i) (fun _ => v)) q.2.1 q.2.2) = _
    unfold assign
    cases b : Nat.beq p.2.1.val q.2.1.val with
    | false => rfl
    | true =>
      change assign p.2.2 (w q.1 q.2.1) (fun _ => v) q.2.2 = _
      unfold assign
      rcases h with h | h | h
      · rw [a] at h; cases h
      · rw [b] at h; cases h
      · rw [h]; rfl

theorem untouched {n : Nat} (w : Row n) {q : Pos n} {es : Escapes n} (h : Miss q es) :
    get (overwrite w es) q = get w q := by
  induction es with
  | nil => rfl
  | cons item es ih =>
    rcases item with ⟨p,v⟩
    rw [overwrite, outside _ h.1, ih h.2]

theorem coo {n : Nat} (w x : Row n) {es : Escapes n} (h : Unique es) :
    dot w x + correction w x es = dot (overwrite w es) x := by
  induction es with
  | nil => exact zadd_zero _
  | cons item es ih =>
    rcases item with ⟨p,v⟩
    rw [overwrite, one_escape, untouched _ h.1, correction, ← zadd_assoc, ih h.2]

end E8Gemv
