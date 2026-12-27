import RneFreeAlphabet.Patterns
/-! Signed words and the counting tools for the mixed-sign theorem. -/
namespace RneFree.Sg

def srun : List Int → Int → Int
  | [], x => x
  | t :: w, x => srun w (R (x + t))

theorem srun_app (w v : List Int) (x : Int) : srun (w ++ v) x = srun v (srun w x) := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => exact ih _

theorem R_mono {x y : Int} (h : x ≤ y) : R x ≤ R y := by
  have := R_cases x; have := R_cases y; omega

theorem srun_mono (w : List Int) {x y : Int} (h : x ≤ y) : srun w x ≤ srun w y := by
  induction w generalizing x y with
  | nil => exact h
  | cons a w ih => exact ih (R_mono (by omega))

/-! ### constructive pigeonhole -/
theorem find (f : Nat → Nat) (c n : Nat) : (∃ i, i < n ∧ f i = c) ∨ ∀ i, i < n → f i ≠ c := by
  induction n with
  | zero => exact Or.inr fun i h => absurd h (Nat.not_lt_zero i)
  | succ n ih =>
    rcases ih with ⟨i, l, e⟩ | h
    · exact Or.inl ⟨i, by omega, e⟩
    · by_cases e : f n = c
      · exact Or.inl ⟨n, by omega, e⟩
      · refine Or.inr fun i l => ?_
        by_cases q : i = n
        · rw [q]; exact e
        · exact h i (by omega)

theorem pigeon (M : Nat) : ∀ f : Nat → Nat, (∀ i, i ≤ M → f i < M) → ∃ i j, i < j ∧ j ≤ M ∧ f i = f j := by
  induction M with
  | zero => intro f h; exact absurd (h 0 (Nat.le_refl 0)) (Nat.not_lt_zero _)
  | succ M ih =>
    intro f h
    rcases find f (f (M+1)) (M+1) with ⟨i, l, e⟩ | nd
    · exact ⟨i, M+1, l, Nat.le_refl _, e⟩
    · obtain ⟨i, j, l, jm, e⟩ := ih (fun i => if f i = M then f (M+1) else f i) (by
        intro i hi
        have a := h i (by omega); have b := h (M+1) (Nat.le_refl _); have c := nd i (by omega)
        show (if f i = M then f (M+1) else f i) < M
        split <;> omega)
      refine ⟨i, j, l, by omega, ?_⟩
      have a := nd i (by omega); have b := nd j (by omega)
      have e' : (if f i = M then f (M+1) else f i) = (if f j = M then f (M+1) else f j) := e
      split at e' <;> split at e' <;> omega

def code (B : Nat) (g : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n+1 => B * code B g n + g n

theorem code_lt (B : Nat) (g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → g i < B) : code B g n < B ^ n := by
  induction n with
  | zero => exact Nat.one_pos
  | succ n ih =>
    have a := ih fun i l => h i (by omega)
    have b := h n (by omega)
    have c : B * (code B g n + 1) ≤ B * B ^ n := Nat.mul_le_mul_left B a
    rw [Nat.mul_succ] at c
    rw [code, Nat.pow_succ, Nat.mul_comm (B ^ n) B]; omega

theorem code_inj (B : Nat) (g h : Nat → Nat) (n : Nat) (a : ∀ i, i < n → g i < B) (b : ∀ i, i < n → h i < B)
    (e : code B g n = code B h n) : ∀ i, i < n → g i = h i := by
  induction n with
  | zero => exact fun i l => absurd l (Nat.not_lt_zero i)
  | succ n ih =>
    have p := a n (by omega); have q := b n (by omega)
    rw [code, code] at e
    have r : g n = h n := by
      have := congrArg (· % B) e
      simp only [Nat.mul_add_mod] at this
      rwa [Nat.mod_eq_of_lt p, Nat.mod_eq_of_lt q] at this
    have s : code B g n = code B h n := Nat.eq_of_mul_eq_mul_left (by omega : 0 < B) (by omega)
    intro i l
    by_cases z : i = n
    · rw [z]; exact r
    · exact ih (fun i l => a i (by omega)) (fun i l => b i (by omega)) s i (by omega)

/-- a family of more tables than values has two equal tables -/
theorem tables (g : Nat → Nat → Nat) (B N M : Nat) (hb : ∀ n i, i < N → g n i < B) (big : B ^ N < M) :
    ∃ n m, n < m ∧ m < M ∧ ∀ i, i < N → g n i = g m i := by
  obtain ⟨n, m, l, h, e⟩ := pigeon (B ^ N) (fun n => code B (g n) N) fun n _ => code_lt B (g n) N (hb n)
  exact ⟨n, m, l, by omega, code_inj B _ _ N (hb n) (hb m) e⟩

theorem lin_exp (c d : Nat) : ∃ j, c * j + d < 2 ^ j := by
  let m := 2 * c + d
  refine ⟨m + m, ?_⟩
  have a : m + 1 ≤ 2 ^ m := Nat.lt_two_pow_self
  have b : (m + 1) * (m + 1) ≤ 2 ^ m * 2 ^ m := Nat.mul_le_mul a a
  rw [Nat.pow_add]
  have e : (m + 1) * (m + 1) = m * m + m + m + 1 := by rw [Nat.succ_mul, Nat.mul_succ]; omega
  have f : m * m = 2 * (c * m) + d * m := by
    show (2 * c + d) * m = _; rw [Nat.add_mul, Nat.mul_assoc]
  have g : c * (m + m) = 2 * (c * m) := by rw [Nat.mul_add]; omega
  have i : d ≤ m := Nat.le_add_left d (2 * c)
  omega

theorem poly_exp (c d N : Nat) : ∃ k, (c * k + d) ^ (N + 1) < 2 ^ k := by
  obtain ⟨j, h⟩ := lin_exp (c * (N + 1)) d
  refine ⟨j * (N + 1), ?_⟩
  rw [Nat.pow_mul]
  refine Nat.pow_lt_pow_left ?_ (Nat.succ_ne_zero N)
  rw [show c * (j * (N + 1)) = c * (N + 1) * j by rw [Nat.mul_comm j, Nat.mul_assoc]]
  exact h

/-! ### monotone rows are determined by threshold counts -/
def cnt (F : Nat → Int) (h : Int) : Nat → Nat
  | 0 => 0
  | n+1 => cnt F h n + if F n < h then 1 else 0

theorem cnt_le (F : Nat → Int) (h : Int) (n : Nat) : cnt F h n ≤ n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih => rw [cnt]; split <;> omega

theorem cnt_ge (F : Nat → Int) (h : Int) (i n : Nat) (l : i < n) (k : ∀ j, j ≤ i → F j < h) : i + 1 ≤ cnt F h n := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [cnt]
    by_cases e : i = n
    · subst e
      have : ∀ m, m ≤ i → m ≤ cnt F h m := by
        intro m; induction m with
        | zero => exact fun _ => Nat.zero_le _
        | succ m im => intro q; rw [cnt, ite_eq_left (k m (by omega))]; have := im (by omega); omega
      rw [ite_eq_left (k i (Nat.le_refl i))]
      have := this i (Nat.le_refl i); omega
    · have := ih (by omega); omega

theorem cnt_stop (F : Nat → Int) (h : Int) (i n : Nat) (k : ∀ j, i ≤ j → j < n → ¬ F j < h) : cnt F h n ≤ i := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    rw [cnt]
    by_cases e : i ≤ n
    · rw [ite_eq_right (k n e (by omega))]; exact ih fun j a b => k j a (by omega)
    · have := cnt_le F h n; split <;> omega

theorem rows (F G : Nat → Int) (S : Nat) (mf : ∀ i j, i ≤ j → F i ≤ F j) (mg : ∀ i j, i ≤ j → G i ≤ G j)
    (i : Nat) (l : i < S) (e : cnt F (G i) S = cnt G (G i) S) : ¬ F i < G i := by
  intro lt
  have a := cnt_ge F (G i) i S l fun j h => by have := mf j i h; omega
  have b := cnt_stop G (G i) i S fun j h _ => by have := mg i j h; omega
  omega
end RneFree.Sg
