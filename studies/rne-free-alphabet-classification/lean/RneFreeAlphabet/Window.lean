import RneFreeAlphabet.Series
namespace RneFree

-- Every exact pre-round sum and every rounded output remains in [B/2,2B).
def Safe (B : Int) : List Nat → Int → Prop
  | [], s => B ≤ 2*s ∧ s < 2*B
  | a::w,s => B ≤ 2*s ∧ B ≤ 2*(s+a) ∧ s+a < 2*B ∧ Safe B w (fl B (s+a))

theorem safe (B : Int) (w : List Nat) (s : Int) (lo : B ≤ 2*s)
    (hi : s + tot w + w.length < 2*B) : Safe B w s := by
  induction w generalizing s with
  | nil =>
    rw [tot,List.length_nil] at hi
    exact ⟨lo,by omega⟩
  | cons a w ih =>
    rw [tot,List.length_cons] at hi
    refine ⟨lo,by omega,by omega,ih _ ?_ ?_⟩ <;> unfold fl <;> repeat' first | omega | split

theorem safe_window (B : Int) (N n : Nat) (low : 2*(N:Int) ≤ B)
    (high : 2+(N:Int)+n < B) (w : List Nat) (t : tot w ≤ N) (l : w.length ≤ n)
    (x : Int) (h : -(N:Int) ≤ x) (u : x ≤ 2) : Safe B w (B+x) :=
  safe B w (B+x) (by omega) (by omega)

def Window (B : Int) (N : Nat) (w v : List Nat) : Prop :=
  ∀ x : Int, -(N:Int) ≤ x → x ≤ 2 → Legal x → serial B w (B+x) = serial B v (B+x)

theorem window_iff (B : Int) (hB : B%4=0) (N : Nat) (w v : List Nat)
    (tw : tot w ≤ N) (tv : tot v ≤ N) : Window B N w v ↔ Same w v := by
  constructor
  · intro h
    apply same_of_sig
    apply sig_of_same N _ _ tw tv
    intro x l u k
    have t := h x l u k
    rw [serial_eq_run B hB, serial_eq_run B hB] at t
    omega
  · intro h x _ _ k
    rw [serial_eq_run B hB,serial_eq_run B hB,h _ k]

-- The decoder is required to work only at a single public length and on the tested seeds.
theorem fixed_injective (B : Int) (hB : B%4=0) (N n : Nat)
    (A : Nat → Prop) (pos : ∀ a, A a → 0<a) (np : ¬ Pattern A)
    {M : Type} (enc : List Nat → M) (dec : M → Int → Int)
    (ok : ∀ w, In A w → tot w ≤ N → w.length = n →
      ∀ x : Int, -(N:Int) ≤ x → x ≤ 2 → Legal x → dec (enc w) (B+x) = serial B w (B+x))
    (w v : List Nat) (iw : In A w) (iv : In A v) (tw : tot w ≤ N) (tv : tot v ≤ N)
    (lw : w.length = n) (lv : v.length = n) (same : enc w = enc v) : w = v := by
  apply (free_iff_no_pattern A pos).mpr np w v iw iv
  apply (window_iff B hB N w v tw tv).mp
  intro x l u k
  rw [← ok w iw tw lw x l u k, same, ok v iv tv lv x l u k]

def Four (a : Nat) := a=5 ∨ a=6 ∨ a=7 ∨ a=18

theorem proper_free (A : Nat → Prop) (sub : ∀ a, A a → Four a)
    (miss : ¬ (A 5 ∧ A 6 ∧ A 7 ∧ A 18)) : Free A := by
  have all : ∀ a, A a → a=5 ∨ a=6 ∨ a=7 ∨ a=18 := sub
  apply (free_iff_no_pattern A (fun a h => by have := all a h; omega)).mpr
  intro bad
  cases bad with
  | f1 z y i _ _ _ _ => have := all z i; omega
  | f2 z a b i _ _ _ _ _ _ => have := all z i; omega
  | f3 z a b i _ _ _ _ _ _ => have := all z i; omega
  | f4 a c b i j _ _ _ _ _ _ => have := all a i; have := all c j; omega
  | f5 a i j _ => have := all a i; have := all _ j; omega
  | f6 u d e i j k _ _ _ rel =>
    have := all u i; have := all d j; have := all e k
    have x : u=5 := by omega
    have y : d=7 := by omega
    subst u; subst d
    omega
  | f7 u d e f i j k l _ _ _ _ _ _ =>
    have := all u i; have := all d j; have := all e k; have := all f l
    have x : u=5 := by omega
    have y : d=7 := by omega
    subst u; subst d
    apply miss
    by_cases h : e=6
    · have t : f=18 := by omega
      subst e; subst f; exact ⟨i,k,j,l⟩
    · have t : f=6 := by omega
      have z : e=18 := by omega
      subst e; subst f; exact ⟨i,l,j,k⟩
  | f8 s d i _ _ _ => have := all s i; omega
  | f9 e f i _ _ _ _ _ => have := all _ i; omega
  | f10 u e i _ _ _ _ _ => have := all _ i; omega

theorem four_collision : Same [6,5,7,5] [18,5] := by
  apply same_of_sig
  refine ⟨rfl,rfl,?_⟩
  have finite : ∀ j : Fin 23, dig (rst .flat [5,7,5,6] j.val) = dig (rst .flat [5,18] j.val) :=
    by decide +kernel
  exact fun i h => finite ⟨i,h⟩

end RneFree
