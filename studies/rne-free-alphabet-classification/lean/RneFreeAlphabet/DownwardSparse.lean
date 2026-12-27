import RneFreeAlphabet.Downward
/-! Decoder A: at most one even letter e, odd letters distinct mod e. -/
namespace RneFree.Neg

theorem cor_nil (x : Int) : cor [] x = 0 := by unfold cor; simp only [nrun, tot]; omega

theorem ph_symm {p : Int} {w v : List Nat} (h : Ph p w v) : Ph p v w := fun x a b => (h x a b).symm

theorem mul_mod4 (k e : Nat) (h : e % 4 = 0) : (k * e) % 4 = 0 := by rw [Nat.mul_mod, h]; rfl
theorem mul_mod2 (k e : Nat) (h : e % 2 = 0) : (k * e) % 2 = 0 := by rw [Nat.mul_mod, h]; rfl

theorem ph_pw {p : Int} (k e : Nat) (he : e % 2 = 0) (hp : p = 0 ∨ p = 2) {w v : List Nat}
    (h : Ph p (pw k e w) (pw k e v)) : ∃ q : Int, (q = 0 ∨ q = 2) ∧ Ph q w v := by
  have ev := mul_mod2 k e he
  refine ⟨(p - (k * e : Nat)) % 4, by omega, ?_⟩
  intro y hy hq
  have t := h (y + (k * e : Nat)) (by omega) (by omega)
  rw [cor_pw _ _ _ _ he (by omega), cor_pw _ _ _ _ he (by omega)] at t
  have c : y + ((k * e : Nat) : Int) - (k * e : Nat) = y := by omega
  rwa [c] at t

theorem after {e k o : Nat} (t : List Nat) (he : e % 2 = 0) (ho : o % 2 = 1) (m : Nat) (hm : m % 2 = 1)
    (l : m < k * e + o) :
    cor (pw k e (o :: t)) ((m : Nat) + 3) = 0 ∨ cor (pw k e (o :: t)) ((m : Nat) + 3) = -1 := by
  have ev := mul_mod2 k e he
  by_cases g : m + 3 ≤ k * e + o
  · exact Or.inl (zero_before e k o t he _ (by omega) (by omega))
  · refine Or.inr ?_
    rw [cor_pw _ _ _ _ he (by omega), cor_one _ _ _ (by omega)]

/-- what makes the first odd event visible -/
def Vis (A : Nat → Prop) (e : Nat) (p : Int) : Prop :=
  (p = 0 ∧ e % 4 = 0 ∧ ∀ a, A a → a % 2 = 1 → a % 4 = 3) ∨ (¬ A 3 ∧ ¬ (A 1 ∧ A 2))

theorem vis_use {A : Nat → Prop} {e : Nat} {p : Int} (pos : ∀ a, A a → 0 < a) (V : Vis A e p)
    (k o : Nat) (t : List Nat) (ao : A o) (ho : o % 2 = 1) (it : ∀ a, a ∈ t → A a) :
    (k * e + o + 1 : Int) % 4 = p ∨ 0 ≤ cor t 4 := by
  rcases V with ⟨p0, e4, c⟩ | ⟨n3, n12⟩
  · have a := mul_mod4 k e e4
    have b := c o ao ho
    have q : ((k * e : Nat) : Int) = (k:Int) * e := Int.natCast_mul k e
    refine Or.inl ?_; omega
  · exact Or.inr (cor4 t (fun a h => pos a (it a h)) (fun a h e => n3 (by rw [← e]; exact it a h))
      (fun h => n12 ⟨it 1 h.1, it 2 h.2⟩))

theorem decA (A : Nat → Prop) (e : Nat) (e0 : 0 < e) (he : e % 2 = 0) (pos : ∀ a, A a → 0 < a)
    (one : ∀ a, A a → a % 2 = 0 → a = e)
    (inc : ∀ a b, A a → A b → a % 2 = 1 → b % 2 = 1 → a < b → (b - a) % e ≠ 0)
    (n : Nat) : ∀ (p : Int) (w v : List Nat), (p = 0 ∨ p = 2) → Vis A e p → w.length ≤ n → In A w → In A v →
      tot w = tot v → Ph p w v → w = v := by
  have diff : ∀ k j o o' : Nat, A o → A o' → o % 2 = 1 → o' % 2 = 1 → k * e + o = j * e + o' → ¬ o < o' := by
    intro k j o o' a b c d s l
    apply inc o o' a b c d l
    have q : o' - o = (k - j) * e := by rw [Nat.sub_mul]; omega
    rw [q]; exact Nat.mul_mod_left _ _
  induction n with
  | zero =>
    intro p w v _ _ l _ iv t _
    cases w with
    | cons a w => rw [List.length_cons] at l; omega
    | nil =>
      cases v with
      | nil => rfl
      | cons b v => have := pos b (iv b List.mem_cons_self); simp only [tot] at t; omega
  | succ n ih =>
    intro p w v hp V l iw iv t h
    rcases split e w (fun a h => one a (iw a h)) with ⟨k, r⟩ | ⟨k, o, x, r, o1, om, xm⟩ <;>
    rcases split e v (fun a h => one a (iv a h)) with ⟨j, s⟩ | ⟨j, o', y, s, o1', om', ym⟩
    · rw [r, s, tot_pw, tot_pw] at t
      simp only [tot] at t
      rw [r, s, Nat.eq_of_mul_eq_mul_right e0 (by omega : k * e = j * e)]
    · exfalso
      have z : ∀ q : Int, q % 2 = 0 → cor w q = 0 := fun q hq => by rw [r, cor_pw _ _ _ _ he hq, cor_nil]
      have ev := mul_mod2 j e he
      rw [s] at h
      exact clash hp e j o' y w he o1' (vis_use pos V j o' y (iv _ om') o1' fun a h => iv a (ym a h))
        (fun q hq _ => z q hq) (Or.inl (z _ (by omega))) (ph_symm h)
    · exfalso
      have z : ∀ q : Int, q % 2 = 0 → cor v q = 0 := fun q hq => by rw [s, cor_pw _ _ _ _ he hq, cor_nil]
      have ev := mul_mod2 k e he
      rw [r] at h
      exact clash hp e k o x v he o1 (vis_use pos V k o x (iw _ om) o1 fun a h => iw a (xm a h))
        (fun q hq _ => z q hq) (Or.inl (z _ (by omega))) h
    · have ek := mul_mod2 k e he
      have ej := mul_mod2 j e he
      rw [r, s] at h
      by_cases lt : k * e + o < j * e + o'
      · exact (clash hp e k o x _ he o1 (vis_use pos V k o x (iw _ om) o1 fun a h => iw a (xm a h))
          (fun q hq lq => zero_before e j o' y he q hq (by omega)) (after y he o1' _ (by omega) lt) h).elim
      by_cases gt : j * e + o' < k * e + o
      · exact (clash hp e j o' y _ he o1' (vis_use pos V j o' y (iv _ om') o1' fun a h => iv a (ym a h))
          (fun q hq lq => zero_before e k o x he q hq (by omega)) (after x he o1 _ (by omega) gt) (ph_symm h)).elim
      have d1 := diff k j o o' (iw _ om) (iv _ om') o1 o1' (by omega)
      have d2 := diff j k o' o (iv _ om') (iw _ om) o1' o1 (by omega)
      have oo : o = o' := by omega
      subst oo
      have kj : k = j := Nat.eq_of_mul_eq_mul_right e0 (by omega : k * e = j * e)
      subst kj
      obtain ⟨q, hq, H⟩ := ph_pw k e he hp h
      rw [r, len_pw, List.length_cons] at l
      rw [r, s, tot_pw, tot_pw] at t
      simp only [tot] at t
      have V0 : Vis A e 0 := by
        rcases V with ⟨_, a, b⟩ | b
        · exact Or.inl ⟨rfl, a, b⟩
        · exact Or.inr b
      rw [r, s, ih 0 x y (Or.inl rfl) V0 (by omega) (fun a h => iw a (xm a h)) (fun a h => iv a (ym a h))
        (by omega) (ph_tail hq o1 H)]
end RneFree.Neg
