/-
SPDX-License-Identifier: Apache-2.0
A PSHUFB destination dword selects two or three consecutive bytes. Every
other byte is zero. A separate schedule uses two overlapping 64-bit loads.
-/
import E8Gemv.Packing

namespace E8Gemv

/-- Little-endian assembly, taking one source byte at each step. -/
def bytes : Nat → Nat → Nat
  | 0, _ => 0
  | n+1, x => low 8 x + 256 * bytes n (shr 8 x)

theorem bytes_low (n x : Nat) : bytes n x = low (8*n) x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    rw [bytes, ih, Nat.mul_succ, Nat.add_comm (8*n), low_add 8]

abbrev Lane := Nat × Nat × Nat

def Lane.start (l : Lane) := l.1   -- first selected byte
def Lane.count (l : Lane) := l.2.1 -- number of selected bytes
def Lane.shift (l : Lane) := l.2.2 -- shift before masking

def lane12 : Nat → Lane
  | 0 => ⟨0,2,0⟩ | 1 => ⟨1,2,4⟩ | 2 => ⟨3,2,0⟩ | 3 => ⟨4,2,4⟩
  | 4 => ⟨6,2,0⟩ | 5 => ⟨7,2,4⟩ | 6 => ⟨9,2,0⟩ | _ => ⟨10,2,4⟩

def lane15 : Nat → Lane
  | 0 => ⟨0,2,0⟩ | 1 => ⟨1,3,7⟩ | 2 => ⟨3,3,6⟩ | 3 => ⟨5,3,5⟩
  | 4 => ⟨7,3,4⟩ | 5 => ⟨9,3,3⟩ | 6 => ⟨11,3,2⟩ | _ => ⟨13,2,1⟩

def pair12 : Nat → Lane
  | 0 => ⟨0,8,0⟩ | 1 => ⟨0,8,12⟩ | 2 => ⟨0,8,24⟩ | 3 => ⟨0,8,36⟩
  | 4 => ⟨4,8,16⟩ | 5 => ⟨4,8,28⟩ | 6 => ⟨4,8,40⟩ | _ => ⟨4,8,52⟩

def pair15 : Nat → Lane
  | 0 => ⟨0,8,0⟩ | 1 => ⟨0,8,15⟩ | 2 => ⟨0,8,30⟩ | 3 => ⟨0,8,45⟩
  | 4 => ⟨7,8,4⟩ | 5 => ⟨7,8,19⟩ | 6 => ⟨7,8,34⟩ | _ => ⟨7,8,49⟩

def allLanes : Nat → (Nat → Prop) → Prop
  | 0, _ => True
  | n+1, p => p 0 ∧ allLanes n (fun i => p (i+1))

theorem all_elim {n : Nat} {p : Nat → Prop} (h : allLanes n p) (i : Fin n) : p i.val := by
  induction n generalizing p with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rcases i with ⟨j,hj⟩
    cases j with
    | zero => exact h.1
    | succ j => exact ih (p := fun k => p (k+1)) h.2 ⟨j,Nat.lt_of_succ_lt_succ hj⟩

/-- Offset, enough bits, and no read outside the eight-ID payload. -/
def Schedule (w : Nat) (s : Nat → Lane) : Prop :=
  allLanes 8 (fun i =>
    8 * (s i).start + (s i).shift = w*i ∧
    Nat.ble ((s i).shift + w) (8 * (s i).count) = true ∧
    Nat.ble ((s i).start + (s i).count) w = true)

theorem schedule12 : Schedule 12 lane12 := by
  repeat first | apply And.intro | rfl | exact True.intro

theorem schedule15 : Schedule 15 lane15 := by
  repeat first | apply And.intro | rfl | exact True.intro

theorem schedulePair12 : Schedule 12 pair12 := by
  repeat first | apply And.intro | rfl | exact True.intro

theorem schedulePair15 : Schedule 15 pair15 := by
  repeat first | apply And.intro | rfl | exact True.intro

theorem window_in_bounds {w : Nat} {s : Nat → Lane} (h : Schedule w s) (i : Fin 8) :
    (s i.val).start + (s i.val).count ≤ w :=
  Nat.le_of_ble_eq_true (all_elim h i).2.2

def lookup (w : Nat) (s : Nat → Lane) (word : Nat) (i : Fin 8) : Nat :=
  let l := s i.val
  low w (shr l.shift (bytes l.count (shr (8*l.start) word)))

theorem spare_bits {a b : Nat} (h : a ≤ b) : ∃ c, b = a + c := by
  induction h with
  | refl => exact ⟨0,rfl⟩
  | step _ ih =>
    obtain ⟨c,hc⟩ := ih
    exact ⟨c+1,congrArg Nat.succ hc⟩

theorem schedule_slice {w : Nat} {s : Nat → Lane} (h : Schedule w s) (word : Nat) (i : Fin 8) :
    lookup w s word i = low w (shr (w*i.val) word) := by
  obtain ⟨start, room, _⟩ := all_elim h i
  have r := Nat.le_of_ble_eq_true room
  obtain ⟨extra, hwidth⟩ := spare_bits r
  dsimp only [lookup]
  rw [bytes_low, hwidth, Nat.add_assoc, slice_window, start]

theorem schedule_unpack {w count : Nat} {s : Nat → Lane} (h : Schedule w s)
    (hc : count ≤ 2^w) {ids : Fin 8 → Nat} (hi : Valid count ids) (i : Fin 8) :
    lookup w s (pack w ids) i = ids i := by
  rw [schedule_slice h]
  exact unpack (fun j => Nat.lt_of_lt_of_le (hi j) hc) i

theorem e12_unpack {ids : Fin 8 → Nat} (hi : Valid 3985 ids) (i : Fin 8) :
    lookup 12 lane12 (pack 12 ids) i = ids i ∧ lookup 12 pair12 (pack 12 ids) i = ids i :=
  ⟨schedule_unpack schedule12 (Nat.le_of_ble_eq_true rfl) hi i,
   schedule_unpack schedulePair12 (Nat.le_of_ble_eq_true rfl) hi i⟩

theorem e15_unpack {ids : Fin 8 → Nat} (hi : Valid 31361 ids) (i : Fin 8) :
    lookup 15 lane15 (pack 15 ids) i = ids i ∧ lookup 15 pair15 (pack 15 ids) i = ids i :=
  ⟨schedule_unpack schedule15 (Nat.le_of_ble_eq_true rfl) hi i,
   schedule_unpack schedulePair15 (Nat.le_of_ble_eq_true rfl) hi i⟩

end E8Gemv
