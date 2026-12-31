import Init
namespace Dial
set_option maxHeartbeats 1200000

def Bijective32 (f : Nat → Nat) : Prop :=
  (∀ i, f i < 32) ∧
  (∀ i j, i < 32 → j < 32 → f i = f j → i = j) ∧
  (∀ b, b < 32 → ∃ i, i < 32 ∧ f i = b)

private theorem cover (f : Nat → Nat) (bound : ∀ i, f i < 32)
    (inj : ∀ i j, i < 32 → j < 32 → f i = f j → i = j) : Bijective32 f := by
  refine ⟨bound, inj, ?_⟩
  intro b hb
  have nd : ((List.range 32).map f).Nodup := by
    apply List.pairwise_map.mpr
    exact List.Pairwise.imp_of_mem (fun {i j} hi hj ne eq =>
      ne (inj i j (List.mem_range.mp hi) (List.mem_range.mp hj) eq)) List.nodup_range
  have mem : b ∈ (List.range 32).map f := by
    apply Classical.byContradiction
    intro miss
    have full := List.nodup_cons.mpr (And.intro miss nd)
    have sub : b :: (List.range 32).map f ⊆ List.range 32 := by
      intro x hx
      rcases List.mem_cons.mp hx with eq | h
      · exact List.mem_range.mpr (eq ▸ hb)
      · obtain ⟨a, _, rfl⟩ := List.mem_map.mp h
        exact List.mem_range.mpr (bound a)
    have bad := full.length_le_of_subset sub
    simp at bad
  obtain ⟨i, hi, eq⟩ := List.mem_map.mp mem
  exact ⟨i, List.mem_range.mp hi, eq⟩

theorem panel (off : Nat) : Bijective32 (fun i => (off+i)%32) := by
  apply cover
  · intro i
    exact Nat.mod_lt _ (by decide)
  · intro i j hi hj he
    omega

-- A panel contains L consecutive rows of w words, w*L=32.
-- For wider rows use w=32, L=1 and fold the column panel into off.
def bank (w L s off i : Nat) : Nat :=
  (off + (s*(i/L) + w*(i%L)))%32

theorem column (w L s inv off : Nat) (wp : 0 < w) (lp : 0 < L)
    (width : w*L = 32) (inverse : (inv*s)%32 = 1) :
    Bijective32 (bank w L s off) := by
  apply cover
  · intro i
    exact Nat.mod_lt _ (by decide)
  intro i j hi hj eq
  unfold bank at eq
  have strip : (s*(i/L)+w*(i%L))%32 = (s*(j/L)+w*(j%L))%32 := by omega
  have wd : w ∣ 32 := ⟨L,width.symm⟩
  have e := congrArg (fun x => x%w) strip
  rw [Nat.mod_mod_of_dvd _ wd, Nat.mod_mod_of_dvd _ wd,
      Nat.add_mul_mod_self_left, Nat.add_mul_mod_self_left] at e
  have recover (x : Nat) (hx : x < 32) : (inv*((s*(x/L))%w))%w = x/L := by
    rw [Nat.mul_mod_mod, ← Nat.mul_assoc, ← Nat.mod_mod_of_dvd (inv*s*(x/L)) wd,
        ← Nat.mod_mul_mod, inverse, Nat.one_mul, Nat.mod_mod_of_dvd _ wd]
    exact Nat.mod_eq_of_lt ((Nat.div_lt_iff_lt_mul lp).mpr (width.symm ▸ hx))
  have group : i/L = j/L := by rw [← recover i hi, e, recover j hj]
  rw [group] at strip
  have small (x : Nat) : w*(x%L) < 32 := by
    rw [← width]
    exact Nat.mul_lt_mul_of_pos_left (Nat.mod_lt _ lp) wp
  have si := small i
  have sj := small j
  have same : w*(i%L) = w*(j%L) := by omega
  have r := Nat.mul_left_cancel wp same
  have di := Nat.div_add_mod i L
  rw [group,r,Nat.div_add_mod] at di
  exact di.symm

theorem goldenColumn (w L off : Nat) (wp : 0 < w) (lp : 0 < L) (width : w*L = 32) :
    Bijective32 (bank w L 13 off) := column w L 13 5 off wp lp width (by decide)

-- Time is measured at half-open boundaries. Prefetch of tile i+1 starts
-- at the first consumer cycle of tile i.
def useAt (f c t : Nat) := f + t * max f c
def issue (f c : Nat) : Nat → Nat
  | 0 => 0
  | t+1 => useAt f c t
def finish (f c t : Nat) := useAt f c t + c

theorem recurrence (f c t : Nat) :
    useAt f c (t+1) = max (issue f c (t+1)+f) (finish f c t) := by
  simp only [issue, finish, useAt, Nat.add_mul, Nat.one_mul]
  omega

theorem doubleBuffer (f c t : Nat) :
    issue f c t + f ≤ useAt f c t ∧
    finish f c t ≤ issue f c (t+2) ∧
    t%2 ≠ (t+1)%2 ∧ t%2 = (t+2)%2 := by
  refine ⟨?_, ?_, by omega, by omega⟩
  · cases t with
    | zero => simp [useAt,issue]
    | succ t => rw [recurrence]; exact Nat.le_max_left _ _
  · rw [issue, recurrence]
    exact Nat.le_max_right _ _

theorem bubbleIff (f c t : Nat) :
    useAt f c (t+1) = finish f c t ↔ f ≤ c := by
  rw [recurrence, issue, finish]
  omega

theorem noOverwrite (f c i j : Nat) (order : i < j) (same : i%2 = j%2) :
    finish f c i ≤ issue f c j := by
  cases j with
  | zero => omega
  | succ j =>
    have h : i+1 ≤ j := by omega
    have prod := Nat.mul_le_mul_right (max f c) h
    rw [Nat.succ_mul] at prod
    rw [issue, finish, useAt, useAt]
    omega

#print axioms panel
#print axioms column
#print axioms goldenColumn
#print axioms recurrence
#print axioms doubleBuffer
#print axioms bubbleIff
#print axioms noOverwrite
end Dial

namespace LUT
def table (x : Int) : List Int :=
  let b := x+x
  let c := b+x
  let d := b+b
  [0,x,b,c,d,d+x,c+c,d+c,d+d]

def lookup (x : Int) (q : Nat) : Int :=
  if 8 ≤ q then (table x).getD (q-8) 0 else -((table x).getD (8-q) 0)

theorem entry (x : Int) (q : Nat) (h : q < 16) :
    lookup x q = x * (Int.ofNat q - 8) := by
  have v : q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 ∨ q = 4 ∨ q = 5 ∨ q = 6 ∨ q = 7 ∨
      q = 8 ∨ q = 9 ∨ q = 10 ∨ q = 11 ∨ q = 12 ∨ q = 13 ∨ q = 14 ∨ q = 15 := by omega
  rcases v with h0|h0|h0|h0|h0|h0|h0|h0|h0|h0|h0|h0|h0|h0|h0|h0 <;>
    subst q <;> simp [lookup, table, List.getD] <;> omega

theorem dot (a b c d : Int) (i j k l : Nat) (hi : i < 16) (hj : j < 16)
    (hk : k < 16) (hl : l < 16) :
    (lookup a i + lookup b j) + (lookup c k + lookup d l) =
      (a*(Int.ofNat i-8) + b*(Int.ofNat j-8)) +
      (c*(Int.ofNat k-8) + d*(Int.ofNat l-8)) := by
  rw [entry _ _ hi, entry _ _ hj, entry _ _ hk, entry _ _ hl]
#print axioms entry
#print axioms dot
end LUT
