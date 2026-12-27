import Init
/-! Part 1. The serial map of a word and its phase string. Words are in execution
order for `run`, and in reading order (last letter first) for `ex`, `rst`. -/
namespace RneFree

inductive Mode where
  | flat | up | down
  deriving DecidableEq

/-- Offset from B=2^p in units of ulp just below B; round to nearest, ties to even. -/
def R (x : Int) : Int :=
  if x ≤ 0 then x else if x % 4 = 1 then x - 1 else if x % 4 = 3 then x + 1 else x

def run : List Nat → Int → Int
  | [], x => x
  | a :: w, x => run w (R (x + (a : Int)))

def tot : List Nat → Nat
  | [] => 0
  | a :: w => a + tot w

def adv (p : Mode) (a : Nat) : Mode :=
  if a % 4 = 1 then .up else if a % 4 = 3 then .down else
  if a % 4 = 2 then
    match p with
    | .flat => .flat
    | .up => .down
    | .down => .up
  else p

/-- exit phase, reading order -/
def ex (p : Mode) : List Nat → Mode
  | [] => p
  | a :: u => ex (adv p a) u

/-- eight periodic states: 0..3 on the 0110 orbit, 4..7 on the 0200 orbit -/
def orb : Mode → Nat → Nat
  | .flat, k => k % 4
  | .up, k => 4 + k % 4
  | .down, k => 4 + (k + 3) % 4

def dig (o : Nat) : Nat := if o = 1 ∨ o = 2 then 1 else if o = 5 then 2 else 0

/-- state at position j when u is read from phase p -/
def rst (p : Mode) : List Nat → Nat → Nat
  | [], j => orb p j
  | a :: u, j => if j < a then orb p j else rst (adv p a) u (j - a)

def gain (p : Mode) (x : Int) : Int :=
  match p with
  | .flat => x
  | .up => x + x % 4
  | .down => x - x % 4

theorem m4 (a : Nat) : a % 4 = 0 ∨ a % 4 = 1 ∨ a % 4 = 2 ∨ a % 4 = 3 := by omega

theorem tot_app (u v : List Nat) : tot (u ++ v) = tot u + tot v := by
  induction u with
  | nil => simp [tot]
  | cons a u ih => simp only [List.cons_append, tot, ih]; omega

theorem tot_rev (u : List Nat) : tot u.reverse = tot u := by
  induction u with
  | nil => rfl
  | cons a u ih => rw [List.reverse_cons, tot_app, ih]; simp only [tot]; omega

theorem ex_app (p : Mode) (u v : List Nat) : ex p (u ++ v) = ex (ex p u) v := by
  induction u generalizing p with
  | nil => rfl
  | cons a u ih => simp only [List.cons_append, ex, ih]

theorem rst_cons_lt (p : Mode) (a : Nat) (u : List Nat) (j : Nat) (h : j < a) :
    rst p (a :: u) j = orb p j := by simp only [rst, h, ↓reduceIte]

theorem rst_cons_ge (p : Mode) (a : Nat) (u : List Nat) (j : Nat) (h : a ≤ j) :
    rst p (a :: u) j = rst (adv p a) u (j - a) := by
  have : ¬ j < a := by omega
  simp only [rst, this, ↓reduceIte]

theorem rst_lt (p : Mode) (u v : List Nat) (j : Nat) (h : j < tot u) :
    rst p (u ++ v) j = rst p u j := by
  induction u generalizing p j with
  | nil => simp [tot] at h
  | cons a u ih =>
    simp only [tot] at h
    rw [List.cons_append]
    by_cases g : j < a
    · rw [rst_cons_lt _ _ _ _ g, rst_cons_lt _ _ _ _ g]
    · rw [rst_cons_ge _ _ _ _ (by omega), rst_cons_ge _ _ _ _ (by omega), ih _ _ (by omega)]

theorem rst_le (p : Mode) (u v : List Nat) (j : Nat) (h : tot u ≤ j) :
    rst p (u ++ v) j = rst (ex p u) v (j - tot u) := by
  induction u generalizing p j with
  | nil => simp [tot, ex]
  | cons a u ih =>
    simp only [tot] at *
    rw [List.cons_append, rst_cons_ge _ _ _ _ (by omega), ih _ _ (by omega)]
    simp only [ex]; congr 1; omega

theorem rst_ge (p : Mode) (u : List Nat) (j : Nat) (h : tot u ≤ j) :
    rst p u j = orb (ex p u) (j - tot u) := by
  have := rst_le p u [] j h
  rwa [List.append_nil] at this

theorem dig_cases (o : Nat) : ((o = 1 ∨ o = 2) ∧ dig o = 1) ∨ (o = 5 ∧ dig o = 2) ∨
    (o ≠ 1 ∧ o ≠ 2 ∧ o ≠ 5 ∧ dig o = 0) := by
  unfold dig
  by_cases h : o = 1 ∨ o = 2
  · rw [ite_eq_left h]; exact Or.inl ⟨h, rfl⟩
  · rw [ite_eq_right h]
    by_cases k : o = 5
    · rw [ite_eq_left k]; exact Or.inr (Or.inl ⟨k, rfl⟩)
    · rw [ite_eq_right k]; exact Or.inr (Or.inr ⟨fun e => h (Or.inl e), fun e => h (Or.inr e), k, rfl⟩)

theorem R_cases (x : Int) : (x ≤ 0 ∧ R x = x) ∨ (0 < x ∧ x % 4 = 1 ∧ R x = x - 1) ∨
    (0 < x ∧ x % 4 = 3 ∧ R x = x + 1) ∨ (0 < x ∧ x % 2 = 0 ∧ R x = x) := by
  unfold R
  by_cases h : x ≤ 0
  · rw [ite_eq_left h]; exact Or.inl ⟨h, rfl⟩
  · rw [ite_eq_right h]
    by_cases k : x % 4 = 1
    · rw [ite_eq_left k]; exact Or.inr (Or.inl ⟨by omega, k, rfl⟩)
    · rw [ite_eq_right k]
      by_cases l : x % 4 = 3
      · rw [ite_eq_left l]; exact Or.inr (Or.inr (Or.inl ⟨by omega, l, rfl⟩))
      · rw [ite_eq_right l]; exact Or.inr (Or.inr (Or.inr ⟨by omega, by omega, rfl⟩))

theorem R_even (x : Int) (h : 0 ≤ x) : 0 ≤ R x ∧ R x % 2 = 0 := by
  unfold R
  constructor <;> repeat' first | omega | split

theorem R_nonpos (x : Int) (h : x ≤ 0) : R x = x := by rcases R_cases x with h|h|h|h <;> omega

theorem transition (p : Mode) (a : Nat) (x : Int) (h : 0 ≤ x) (e : x % 2 = 0) :
    gain p (R (x+a)) - gain p (R a) = gain (adv p a) x := by
  have h₁ : R (x+a) = x + a + (if (x + a) % 4 = 1 then -1 else if (x + a) % 4 = 3 then 1 else 0) := by
    unfold R; repeat' first | omega | split
  have h₂ : R a = (a : Int) + (if (a : Int) % 4 = 1 then -1 else if (a : Int) % 4 = 3 then 1 else 0) := by
    unfold R; repeat' first | omega | split
  rw [h₁, h₂]
  have X : x % 4 = 0 ∨ x % 4 = 2 := by omega
  rcases m4 a with A|A|A|A <;> rcases X with X|X <;>
    cases p <;> simp [adv, A, gain] <;> (repeat' first | omega | split)

theorem upper (w : List Nat) (x : Int) (h : 0 ≤ x) (e : x % 2 = 0) :
    run w x = run w 0 + gain (ex .flat w.reverse) x := by
  induction w generalizing x with
  | nil => simp [run, ex, gain]
  | cons a w ih =>
    rw [List.reverse_cons, ex_app]
    simp only [run, Int.zero_add, ex]
    have r := R_even (x + a) (by omega)
    have s := R_even a (by omega)
    rw [ih _ r.1 r.2, ih _ s.1 s.2]
    have t := transition (ex .flat w.reverse) a x h e
    omega

theorem dig_eq (p : Mode) (j : Nat) :
    gain p (R (j+1)) - gain p (R j) = 2 * (dig (orb p j) : Int) := by
  have a := R_cases (j+1)
  have b := R_cases j
  have d := dig_cases (orb p j)
  cases p <;> simp only [gain, orb] at * <;> omega

theorem run_low (w : List Nat) (x : Int) (h : x + tot w ≤ 0) : run w x = x + tot w := by
  induction w generalizing x with
  | nil => simp [run, tot]
  | cons a w ih =>
    simp only [run, tot] at *
    rw [R_nonpos _ (by omega), ih _ (by omega)]; omega

/-- the phase string is the half-difference string of the serial map -/
theorem digits (w : List Nat) (j : Nat) (h : j < tot w) :
    run w ((j:Int) + 1 - tot w) - run w ((j:Int) - tot w)
      = 2 * (dig (rst .flat w.reverse j) : Int) := by
  induction w with
  | nil => simp [tot] at h
  | cons a w ih =>
    rw [List.reverse_cons]
    simp only [run, tot] at *
    by_cases g : j < tot w
    · rw [rst_lt _ _ _ _ (by rw [tot_rev]; exact g), ← ih g, R_nonpos _ (by omega), R_nonpos _ (by omega)]
      congr 2 <;> omega
    · rw [rst_le _ _ _ _ (by rw [tot_rev]; omega), tot_rev]
      have e1 : (j:Int) + 1 - ((a + tot w : Nat):Int) + a = ((j - tot w : Nat) : Int) + 1 := by omega
      have e2 : (j:Int) - ((a + tot w : Nat):Int) + a = ((j - tot w : Nat) : Int) := by omega
      rw [e1, e2]
      have r := R_even (((j - tot w : Nat) : Int) + 1) (by omega)
      have s := R_even ((j - tot w : Nat) : Int) (by omega)
      rw [upper w _ r.1 r.2, upper w _ s.1 s.2]
      have t := dig_eq (ex .flat w.reverse) (j - tot w)
      rw [rst_cons_lt _ _ _ _ (by omega)]
      omega

def Legal (x : Int) : Prop := x ≤ 0 ∨ x % 2 = 0

/-- agreement on the finite test window -N..0 together with +2 -/
def SameOn (N : Nat) (w v : List Nat) : Prop :=
  ∀ x : Int, -(N:Int) ≤ x → x ≤ 2 → Legal x → run w x = run v x

def Same (w v : List Nat) : Prop := ∀ x : Int, Legal x → run w x = run v x

/-- signature equality in reading order -/
def Sig (p : Mode) (u v : List Nat) : Prop :=
  tot u = tot v ∧ ex p u = ex p v ∧ ∀ j, j < tot u → dig (rst p u j) = dig (rst p v j)

theorem sig_of_same (N : Nat) (w v : List Nat) (hw : tot w ≤ N) (hv : tot v ≤ N)
    (h : SameOn N w v) : Sig .flat w.reverse v.reverse := by
  have T : tot w = tot v := by
    have := h (-(N:Int)) (by omega) (by omega) (Or.inl (by omega))
    rw [run_low _ _ (by omega), run_low _ _ (by omega)] at this; omega
  refine ⟨by rw [tot_rev, tot_rev, T], ?_, ?_⟩
  · have h0 := h 0 (by omega) (by omega) (Or.inl (by omega))
    have h2 := h 2 (by omega) (by omega) (Or.inr (by omega))
    rw [upper w 2 (by omega) (by omega), upper v 2 (by omega) (by omega)] at h2
    have g : gain (ex .flat w.reverse) 2 = gain (ex .flat v.reverse) 2 := by omega
    revert g
    cases ex .flat w.reverse <;> cases ex .flat v.reverse <;> simp [gain]
  · intro j hj
    rw [tot_rev] at hj
    have a := digits w j hj
    have b := digits v j (by omega)
    rw [h _ (by omega) (by omega) (Or.inl (by omega)),
        h _ (by omega) (by omega) (Or.inl (by omega)), T] at a
    omega

theorem same_of_sig (w v : List Nat) (h : Sig .flat w.reverse v.reverse) : Same w v := by
  obtain ⟨T, E, D⟩ := h
  rw [tot_rev, tot_rev] at T
  rw [tot_rev] at D
  have low : ∀ j : Nat, j ≤ tot w → run w ((j:Int) - tot w) = run v ((j:Int) - tot w) := by
    intro j
    induction j with
    | zero => intro _; rw [run_low _ _ (by omega), run_low _ _ (by omega)]; omega
    | succ j ih =>
      intro hj
      have a := digits w j (by omega)
      have b := digits v j (by omega)
      have i := ih (by omega)
      rw [← T] at b
      rw [D j (by omega)] at a
      have c : ((j+1 : Nat):Int) - tot w = (j:Int) + 1 - tot w := by omega
      rw [c]; omega
  intro x hx
  by_cases h0 : 0 ≤ x
  · have e : x % 2 = 0 := by rcases hx with h|h <;> omega
    rw [upper w x h0 e, upper v x h0 e, E]
    have := low (tot w) (by omega)
    rw [Int.sub_self] at this; omega
  · by_cases h1 : x + tot w ≤ 0
    · rw [run_low _ _ h1, run_low _ _ (by omega)]; omega
    · have := low (x + tot w).toNat (by omega)
      have c : (((x + tot w).toNat : Nat):Int) - tot w = x := by omega
      rwa [c] at this
end RneFree
