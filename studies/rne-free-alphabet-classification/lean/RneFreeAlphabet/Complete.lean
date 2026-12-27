import RneFreeAlphabet.Upward
import RneFreeAlphabet.DownwardMain
import RneFreeAlphabet.Mixed
/-! # The complete classification over all integer alphabets -/
namespace RneFree

/-- every reason for a collision -/
inductive Bad (A : Int → Prop) : Prop
  | zero : A 0 → Bad A
  | mixed (a b : Nat) : 0 < a → 0 < b → A a → A (-(b:Int)) → Bad A
  | pos : Pattern (fun n => 0 < n ∧ A (n:Int)) → Bad A
  | neg : Neg.NPattern (fun n => 0 < n ∧ A (-(n:Int))) → Bad A

def InZ (A : Int → Prop) (w : List Int) : Prop := ∀ a, a ∈ w → A a
def SameZ (w v : List Int) : Prop := ∀ x : Int, Legal x → Sg.srun w x = Sg.srun v x
def FreeZ (A : Int → Prop) : Prop := ∀ w v, InZ A w → InZ A v → SameZ w v → w = v
def FreeZeq (A : Int → Prop) : Prop :=
  ∀ w v, InZ A w → InZ A v → w.length = v.length → SameZ w v → w = v

def up (w : List Nat) : List Int := w.map fun n : Nat => (n : Int)
def dn (w : List Nat) : List Int := w.map fun n : Nat => -(n : Int)

theorem srun_up (w : List Nat) (x : Int) : Sg.srun (up w) x = run w x := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => exact ih _
theorem srun_dn (w : List Nat) (x : Int) : Sg.srun (dn w) x = Neg.nrun w x := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => exact ih _

theorem up_inj {w v : List Nat} (h : up w = up v) : w = v := by
  induction w generalizing v with
  | nil => cases v with
           | nil => rfl
           | cons b v => cases h
  | cons a w ih => cases v with
                   | nil => cases h
                   | cons b v => have t := List.cons.inj h
                                 rw [ih t.2, Int.ofNat.inj t.1]
theorem dn_inj {w v : List Nat} (h : dn w = dn v) : w = v := by
  induction w generalizing v with
  | nil => cases v with
           | nil => rfl
           | cons b v => cases h
  | cons a w ih => cases v with
                   | nil => cases h
                   | cons b v => have t := List.cons.inj h
                                 have q : -(a:Int) = -(b:Int) := t.1
                                 rw [ih t.2, show a = b by omega]

theorem all_up (w : List Int) (h : ∀ a, a ∈ w → 0 < a) : ∃ u, w = up u ∧ ∀ n, n ∈ u → 0 < n ∧ (n:Int) ∈ w := by
  induction w with
  | nil => exact ⟨[], rfl, fun n h => by cases h⟩
  | cons a w ih =>
    obtain ⟨u, e, k⟩ := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    have a0 := h a List.mem_cons_self
    have c : ((a.toNat : Nat) : Int) = a := by omega
    refine ⟨a.toNat :: u, by rw [up, List.map_cons, c, e]; rfl, fun n hn => ?_⟩
    rcases List.mem_cons.mp hn with q | q
    · rw [q, c]; exact ⟨by omega, List.mem_cons_self⟩
    · exact ⟨(k n q).1, List.mem_cons_of_mem _ (k n q).2⟩
theorem all_dn (w : List Int) (h : ∀ a, a ∈ w → a < 0) : ∃ u, w = dn u ∧ ∀ n, n ∈ u → 0 < n ∧ -(n:Int) ∈ w := by
  induction w with
  | nil => exact ⟨[], rfl, fun n h => by cases h⟩
  | cons a w ih =>
    obtain ⟨u, e, k⟩ := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    have a0 := h a List.mem_cons_self
    have c : -(((-a).toNat : Nat) : Int) = a := by omega
    refine ⟨(-a).toNat :: u, by rw [dn, List.map_cons, c, e]; rfl, fun n hn => ?_⟩
    rcases List.mem_cons.mp hn with q | q
    · rw [q, c]; exact ⟨by omega, List.mem_cons_self⟩
    · exact ⟨(k n q).1, List.mem_cons_of_mem _ (k n q).2⟩

theorem scan (p : Int → Prop) [DecidablePred p] (w : List Int) : (∃ a, a ∈ w ∧ p a) ∨ ∀ a, a ∈ w → ¬ p a := by
  induction w with
  | nil => exact Or.inr fun a h => by cases h
  | cons b w ih =>
    by_cases h : p b
    · exact Or.inl ⟨b, List.mem_cons_self, h⟩
    · rcases ih with ⟨a, i, k⟩ | k
      · exact Or.inl ⟨a, List.mem_cons_of_mem _ i, k⟩
      · refine Or.inr fun a i => ?_
        rcases List.mem_cons.mp i with e | i
        · rw [e]; exact h
        · exact k a i

/-- the letters of a word are all of one sign, or include 0 or both signs -/
theorem signs (w : List Int) : (∀ a, a ∈ w → 0 < a) ∨ (∀ a, a ∈ w → a < 0) ∨
    (∃ a, a ∈ w ∧ a = 0) ∨ ∃ a b, a ∈ w ∧ b ∈ w ∧ 0 < a ∧ b < 0 := by
  rcases scan (fun a => a = 0) w with z | z
  · exact Or.inr (Or.inr (Or.inl z))
  rcases scan (fun a => 0 < a) w with p | p
  · rcases scan (fun a => a < 0) w with n | n
    · obtain ⟨a, i, h⟩ := p; obtain ⟨b, j, g⟩ := n
      exact Or.inr (Or.inr (Or.inr ⟨a, b, i, j, h, g⟩))
    · exact Or.inl fun a i => by
        have z1 : ¬ a = 0 := z a i
        have n1 : ¬ a < 0 := n a i
        clear z n p; omega
  · exact Or.inr (Or.inl fun a i => by
      have z1 : ¬ a = 0 := z a i
      have p1 : ¬ 0 < a := p a i
      clear z p; omega)

theorem free_of_good (A : Int → Prop) (h : ¬ Bad A) : FreeZ A := by
  intro w v iw iv S
  have iL : ∀ a, a ∈ w ++ v → A a := fun a k => (List.mem_append.mp k).elim (iw a) (iv a)
  rcases signs (w ++ v) with p | p | ⟨a, i, e⟩ | ⟨a, b, i, j, a0, b0⟩
  · obtain ⟨s, rfl, ks⟩ := all_up w fun a k => p a (List.mem_append_left _ k)
    obtain ⟨t, rfl, kt⟩ := all_up v fun a k => p a (List.mem_append_right _ k)
    rw [(free_iff_no_pattern _ fun n k => k.1).mpr (fun P => h (.pos P)) s t
      (fun n k => ⟨(ks n k).1, iw _ (ks n k).2⟩) (fun n k => ⟨(kt n k).1, iv _ (kt n k).2⟩)
      fun x hx => by rw [← srun_up, ← srun_up, S x hx]]
  · obtain ⟨s, rfl, ks⟩ := all_dn w fun a k => p a (List.mem_append_left _ k)
    obtain ⟨t, rfl, kt⟩ := all_dn v fun a k => p a (List.mem_append_right _ k)
    rw [(Neg.nfree_iff _ fun n k => k.1).mpr (fun P => h (.neg P)) s t
      (fun n k => ⟨(ks n k).1, iw _ (ks n k).2⟩) (fun n k => ⟨(kt n k).1, iv _ (kt n k).2⟩)
      fun x hx => by rw [← srun_dn, ← srun_dn, S x hx]]
  · exact (h (.zero (by rw [← e]; exact iL a i))).elim
  · refine (h (.mixed a.toNat (-b).toNat (by omega) (by omega) ?_ ?_)).elim
    · rw [show ((a.toNat : Nat) : Int) = a by omega]; exact iL a i
    · rw [show -(((-b).toNat : Nat) : Int) = b by omega]; exact iL b j

/-- a nonzero obstruction always gives two different words of the same length -/
theorem collision (A : Int → Prop) (B : Bad A) (z : ¬ A 0) :
    ∃ w v, InZ A w ∧ InZ A v ∧ w.length = v.length ∧ w ≠ v ∧ SameZ w v := by
  cases B with
  | zero h => exact (z h).elim
  | mixed a b a0 b0 ha hb =>
    obtain ⟨w, v, iw, iv, l, n, S⟩ := Sg.mixed_collision a b a0 b0
    exact ⟨w, v, fun x k => (iw x k).elim (fun e => by rw [e]; exact ha) (fun e => by rw [e]; exact hb),
      fun x k => (iv x k).elim (fun e => by rw [e]; exact ha) (fun e => by rw [e]; exact hb), l, n, S⟩
  | pos P =>
    obtain ⟨w, v, iw, iv, l, n, S⟩ := equal_length_collision _ (fun n k => k.1) P
    refine ⟨up w, up v, ?_, ?_, by rw [up, up, List.length_map, List.length_map, l], fun e => n (up_inj e),
      fun x hx => by rw [srun_up, srun_up, S x hx]⟩
    · intro a k; obtain ⟨m, i, e⟩ := List.mem_map.mp k; rw [← e]; exact (iw m i).2
    · intro a k; obtain ⟨m, i, e⟩ := List.mem_map.mp k; rw [← e]; exact (iv m i).2
  | neg P =>
    obtain ⟨w, v, iw, iv, l, n, S⟩ := Neg.coll_of_npattern (fun n k => k.1) P
    refine ⟨dn w, dn v, ?_, ?_, by rw [dn, dn, List.length_map, List.length_map, l], fun e => n (dn_inj e),
      fun x hx => by rw [srun_dn, srun_dn, S x hx]⟩
    · intro a k; obtain ⟨m, i, e⟩ := List.mem_map.mp k; rw [← e]; exact (iw m i).2
    · intro a k; obtain ⟨m, i, e⟩ := List.mem_map.mp k; rw [← e]; exact (iv m i).2

theorem zero_same (x : Int) (h : Legal x) : Sg.srun [0] x = Sg.srun [] x := by
  show R (x + 0) = x
  have := R_cases (x + 0); unfold Legal at h; omega

/-- COMPLETE CLASSIFICATION over arbitrary sets of integers, finite or infinite -/
theorem complete (A : Int → Prop) : FreeZ A ↔ ¬ Bad A := by
  refine ⟨fun F B => ?_, free_of_good A⟩
  have z : ¬ A 0 := by
    intro h
    have := F [0] [] (fun a k => by rw [List.mem_singleton.mp k]; exact h) (fun a k => by cases k) zero_same
    cases this
  obtain ⟨w, v, iw, iv, _, n, S⟩ := collision A B z
  exact n (F w v iw iv S)

/-- the same rule when only equal-length words are compared, for alphabets without 0 -/
theorem complete_equal_length (A : Int → Prop) (z : ¬ A 0) : FreeZeq A ↔ ¬ Bad A := by
  refine ⟨fun F B => ?_, fun h w v iw iv _ S => free_of_good A h w v iw iv S⟩
  obtain ⟨w, v, iw, iv, l, n, S⟩ := collision A B z
  exact n (F w v iw iv l S)

/-- bridge to nearest-even rounding with a power-of-two boundary B -/
def serialZ (B : Int) : List Int → Int → Int
  | [], s => s
  | a :: w, s => serialZ B w (fl B (s + a))

theorem serialZ_eq (B : Int) (hB : B % 4 = 0) (w : List Int) (x : Int) :
    serialZ B w (B + x) = B + Sg.srun w x := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih =>
    have e : fl B (B + x + a) = B + R (x + a) := by
      have := R_cases (x + a); unfold fl; repeat' first | omega | split
    rw [serialZ, Sg.srun, e, ih]

/-- FP32 downward control: same letters, equal sums, different answers -/
theorem fp32_down :
    serialZ 16777216 [-1, -5] 16777220 = 16777215 ∧ serialZ 16777216 [-5, -1] 16777220 = 16777214 := by decide +kernel
end RneFree
