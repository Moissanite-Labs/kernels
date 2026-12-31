import RneFreeAlphabet.Patterns
/-! Part 3. Without a forbidden pattern the serial map determines the word. -/
namespace RneFree

/-! ### The periodic state is backward determined by three digits -/

/-- the predecessor state x at position j, from the state o at j+1 and digits at j, j-1, j-2 -/
def Pv (j o d0 d1 d2 x : Nat) : Prop :=
  (j = 0 → x = 0) ∧ (j ≠ 0 → o = 0 → d0 = 1 → x = 1) ∧ (j ≠ 0 → o = 0 → d0 ≠ 1 → x = 3) ∧
  (o = 1 → x = 0) ∧ (o = 2 → x = 1) ∧ (o = 3 → x = 2) ∧
  (j ≠ 0 → o = 4 → d1 ≠ 0 → x = 7) ∧ (j ≠ 0 → o = 4 → d2 = 2 → x = 7) ∧
  (j ≠ 0 → o = 4 → d1 = 0 → d2 = 1 → x = 0) ∧ (j ≠ 0 → o = 4 → d1 = 0 → d2 = 0 → x = 4) ∧
  (o = 5 → x = 4) ∧ (o = 6 → x = 5) ∧
  (o = 7 → d0 = 1 → x = 2) ∧ (o = 7 → d0 = 2 → x = 5) ∧ (o = 7 → d0 = 0 → x = 6) ∧ o < 8 ∧ d0 < 3 ∧ d2 < 3

theorem pv_fun {j o d0 d1 d2 x y : Nat} (h : Pv j o d0 d1 d2 x) (k : Pv j o d0 d1 d2 y) : x = y := by
  obtain ⟨a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,ho,h0,h2⟩ := h
  obtain ⟨b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15,_,_,_⟩ := k
  have O : o = 0 ∨ o = 1 ∨ o = 2 ∨ o = 3 ∨ o = 4 ∨ o = 5 ∨ o = 6 ∨ o = 7 := by omega
  by_cases J : j = 0
  · rw [a1 J, b1 J]
  rcases O with O|O|O|O|O|O|O|O
  · by_cases c : d0 = 1
    · rw [a2 J O c, b2 J O c]
    · rw [a3 J O c, b3 J O c]
  · rw [a4 O, b4 O]
  · rw [a5 O, b5 O]
  · rw [a6 O, b6 O]
  · by_cases c : d1 = 0
    · have D : d2 = 0 ∨ d2 = 1 ∨ d2 = 2 := by omega
      rcases D with D|D|D
      · rw [a10 J O c D, b10 J O c D]
      · rw [a9 J O c D, b9 J O c D]
      · rw [a8 J O D, b8 J O D]
    · rw [a7 J O c, b7 J O c]
  · rw [a11 O, b11 O]
  · rw [a12 O, b12 O]
  · have D : d0 = 0 ∨ d0 = 1 ∨ d0 = 2 := by omega
    rcases D with D|D|D
    · rw [a15 O D, b15 O D]
    · rw [a13 O D, b13 O D]
    · rw [a14 O D, b14 O D]

theorem adv_cases (q : Mode) (a : Nat) :
    (a % 4 = 0 ∧ adv q a = q) ∨ (a % 4 = 1 ∧ adv q a = .up) ∨ (a % 4 = 3 ∧ adv q a = .down) ∨
    (a % 4 = 2 ∧ q = .flat ∧ adv q a = .flat) ∨ (a % 4 = 2 ∧ q = .up ∧ adv q a = .down) ∨
    (a % 4 = 2 ∧ q = .down ∧ adv q a = .up) := by
  rcases m4 a with A|A|A|A <;> cases q <;> simp [adv, A]

def Loc (s : Nat → Nat) : Prop :=
  ∀ j, Pv j (s (j+1)) (dig (s j)) (dig (s (j-1))) (dig (s (j-2))) (s j)

theorem snoc_vals (w : List Nat) (a : Nat) :
    (∀ j, j < tot w + a → rst .flat (a :: w).reverse j = rst .flat w.reverse j) ∧
    (∀ j, tot w + a ≤ j → rst .flat (a :: w).reverse j
        = orb (adv (ex .flat w.reverse) a) (j - (tot w + a))) ∧
    (∀ j, tot w ≤ j → rst .flat w.reverse j = orb (ex .flat w.reverse) (j - tot w)) := by
  have V3 : ∀ j, tot w ≤ j → rst .flat w.reverse j = orb (ex .flat w.reverse) (j - tot w) := by
    intro j h; have := rst_ge .flat w.reverse j (by rw [tot_rev]; exact h); rwa [tot_rev] at this
  refine ⟨?_, ?_, V3⟩
  · intro j h
    rw [List.reverse_cons]
    by_cases g : j < tot w
    · rw [rst_lt _ _ _ _ (by rw [tot_rev]; exact g)]
    · rw [rst_le _ _ _ _ (by rw [tot_rev]; omega), tot_rev, rst_cons_lt _ _ _ _ (by omega), V3 _ (by omega)]
  · intro j h
    have := rst_ge .flat (a :: w).reverse j (by rw [tot_rev]; simp only [tot]; omega)
    rw [this, tot_rev, List.reverse_cons, ex_app]
    simp only [ex, tot]; congr 1; omega
end RneFree
