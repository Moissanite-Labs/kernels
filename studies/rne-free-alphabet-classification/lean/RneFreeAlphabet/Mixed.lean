import RneFreeAlphabet.Signed
/-! # Any positive letter a together with any negative letter -b gives a collision. -/
namespace RneFree.Sg

/-- net move of one odd-or-even letter on the upper grid -/
def del (t : Int) : Int := if t % 4 = 1 then t - 1 else if t % 4 = 3 then t + 1 else t

theorem del_cases (t : Int) : (t % 4 = 1 ∧ del t = t - 1) ∨ (t % 4 = 3 ∧ del t = t + 1) ∨ (t % 2 = 0 ∧ del t = t) := by
  unfold del
  by_cases h : t % 4 = 1
  · rw [ite_eq_left h]; exact Or.inl ⟨h, rfl⟩
  · rw [ite_eq_right h]
    by_cases k : t % 4 = 3
    · rw [ite_eq_left k]; exact Or.inr (Or.inl ⟨k, rfl⟩)
    · rw [ite_eq_right k]; exact Or.inr (Or.inr ⟨by omega, rfl⟩)

/-- upper seeds on which letters s,t act as translations, two steps at a time -/
def G (O : Prop) (y : Int) : Prop := y % 2 = 0 ∧ (O → y % 4 = 0)

def rp : Nat → Int → List Int
  | 0, _ => []
  | n+1, t => t :: t :: rp n t

theorem rp_run (O : Prop) (t : Int) (c : Nat) (ht : t % 2 = 1 → O) (hc : t ≤ c ∧ -t ≤ c) (n : Nat) (y : Int) (g : G O y)
    (hy : (n * (2 * c + 2) : Nat) < y) :
    srun (rp n t) y = y + n * (2 * del t) ∧ G O (y + n * (2 * del t)) ∧ y - (n * (2 * c + 2) : Nat) ≤ y + n * (2 * del t) := by
  induction n generalizing y with
  | zero => refine ⟨?_, ?_, ?_⟩
            · simp only [rp, srun]; omega
            · have : y + ((0:Nat):Int) * (2 * del t) = y := by omega
              rw [this]; exact g
            · omega
  | succ n ih =>
    have q : (n + 1) * (2 * c + 2) = n * (2 * c + 2) + (2 * c + 2) := Nat.succ_mul _ _
    have r : ((n + 1 : Nat) : Int) * (2 * del t) = n * (2 * del t) + 2 * del t := by
      rw [Int.natCast_add, Int.add_mul]; omega
    have d := del_cases t
    have step : R (R (y + t) + t) = y + 2 * del t ∧ G O (y + 2 * del t) := by
      by_cases o : t % 2 = 1
      · have y4 := g.2 (ht o)
        have a := R_cases (y + t); have b := R_cases (R (y + t) + t)
        exact ⟨by omega, ⟨by omega, fun _ => by omega⟩⟩
      · have a := R_cases (y + t); have b := R_cases (R (y + t) + t)
        have g1 := g.1
        exact ⟨by omega, ⟨by omega, fun k => by have := g.2 k; omega⟩⟩
    obtain ⟨e, f, l⟩ := ih (y + 2 * del t) step.2 (by omega)
    rw [r]
    have z : y + (n * (2 * del t) + 2 * del t) = y + 2 * del t + n * (2 * del t) := by omega
    rw [z]
    refine ⟨?_, f, by omega⟩
    show srun (rp n t) (R (R (y + t) + t)) = _
    rw [step.1, e]

theorem rp_low (t : Int) (c : Nat) (hc : t ≤ c) (n : Nat) (y : Int) (h : y + (n * (2 * c + 2) : Nat) ≤ 0) :
    srun (rp n t) y = y + n * (2 * t) := by
  induction n generalizing y with
  | zero => simp only [rp, srun]; omega
  | succ n ih =>
    have q : (n + 1) * (2 * c + 2) = n * (2 * c + 2) + (2 * c + 2) := Nat.succ_mul _ _
    have r : ((n + 1 : Nat) : Int) * (2 * t) = n * (2 * t) + 2 * t := by
      rw [Int.natCast_add, Int.add_mul]; omega
    show srun (rp n t) (R (R (y + t) + t)) = _
    rw [R_nonpos (y + t) (by omega), R_nonpos _ (by omega), ih _ (by omega), r]; omega

theorem in_rp {A : Int → Prop} {t : Int} (h : A t) (n : Nat) : ∀ x, x ∈ rp n t → A x := by
  induction n with
  | zero => intro x k; cases k
  | succ n ih =>
    intro x k
    rcases List.mem_cons.mp k with e | k
    · rw [e]; exact h
    · rcases List.mem_cons.mp k with e | k
      · rw [e]; exact h
      · exact ih x k

/-! ### the two blocks. P is 2b copies of a, Q is 2a copies of -b. -/
def bU (a b : Nat) : List Int := (rp b a ++ rp b a) ++ (rp a (-(b:Int)) ++ rp a (-(b:Int)))
def bV (a b : Nat) : List Int := (rp b a ++ rp a (-(b:Int))) ++ (rp b a ++ rp a (-(b:Int)))

theorem uv_len (a b : Nat) : (bU a b).length = (bV a b).length := by
  unfold bU bV; repeat rw [List.length_append]
  omega

theorem uv_ne (a b : Nat) (a0 : 0 < a) (b0 : 0 < b) : bU a b ≠ bV a b := by
  unfold bU bV
  rw [List.append_assoc, List.append_assoc]
  intro h
  have h := List.append_cancel_left h
  obtain ⟨n, rfl⟩ : ∃ n, a = n + 1 := ⟨a - 1, by omega⟩
  obtain ⟨m, rfl⟩ : ∃ m, b = m + 1 := ⟨b - 1, by omega⟩
  simp only [rp, List.cons_append] at h
  have := (List.cons.inj h).1
  omega

def wd (a b : Nat) : Nat → Nat → List Int
  | 0, _ => []
  | k+1, n => (if n % 2 = 0 then bU a b else bV a b) ++ wd a b k (n / 2)

theorem wd_len (a b k : Nat) : ∀ n m, (wd a b k n).length = (wd a b k m).length := by
  induction k with
  | zero => exact fun _ _ => rfl
  | succ k ih =>
    intro n m
    rw [wd, wd, List.length_append, List.length_append, ih (n/2) (m/2)]
    have := uv_len a b
    split <;> split <;> omega

theorem wd_inj (a b : Nat) (a0 : 0 < a) (b0 : 0 < b) (k : Nat) : ∀ n m, n < 2 ^ k → m < 2 ^ k →
    wd a b k n = wd a b k m → n = m := by
  induction k with
  | zero => intro n m h g _; rw [Nat.pow_zero] at h g; omega
  | succ k ih =>
    intro n m h g e
    rw [Nat.pow_succ] at h g
    rw [wd, wd] at e
    have L : (if n % 2 = 0 then bU a b else bV a b).length = (if m % 2 = 0 then bU a b else bV a b).length := by
      have := uv_len a b
      split <;> split <;> omega
    have ⟨x, y⟩ := List.append_inj e L
    have t := ih (n/2) (m/2) (by omega) (by omega) y
    have ne := uv_ne a b a0 b0
    by_cases p : n % 2 = 0 <;> by_cases q : m % 2 = 0
    · omega
    · rw [ite_eq_left p, ite_eq_right q] at x; exact (ne x).elim
    · rw [ite_eq_right p, ite_eq_left q] at x; exact (ne x.symm).elim
    · omega

theorem wd_in {A : Int → Prop} (a b : Nat) (ha : A a) (hb : A (-(b:Int))) (k n : Nat) : ∀ x, x ∈ wd a b k n → A x := by
  have j : ∀ {u v : List Int}, (∀ x, x ∈ u → A x) → (∀ x, x ∈ v → A x) → ∀ x, x ∈ u ++ v → A x := by
    intro u v h g x k
    exact (List.mem_append.mp k).elim (h x) (g x)
  have p := in_rp ha b
  have q := in_rp hb a
  induction k generalizing n with
  | zero => intro x k; cases k
  | succ k ih =>
    rw [wd]
    refine j ?_ (ih _)
    split
    · exact j (j p p) (j q q)
    · exact j (j p q) (j p q)

/-- an implication hidden behind a name so that `omega` does not case on an abstract proposition -/
def Imp (p O : Prop) : Prop := p → O

/-- room needed by one block -/
def rm (a b : Nat) : Nat := 2 * (b * (2 * a + 2)) + 2 * (a * (2 * b + 2))
def dr (a b : Nat) : Int := 2 * (b * (2 * del a)) + 2 * (a * (2 * del (-(b:Int))))

theorem block_high (a b : Nat) (O : Prop) (oa : Imp (a % 2 = 1) O) (ob : Imp (b % 2 = 1) O) (y : Int) (g : G O y)
    (h : (rm a b : Nat) < y) :
    srun (bU a b) y = y + dr a b ∧ srun (bV a b) y = y + dr a b ∧ G O (y + dr a b) := by
  unfold rm at h
  have P := rp_run O (a:Int) a (fun h => oa (by omega)) ⟨by omega, by omega⟩ b
  have Q := rp_run O (-(b:Int)) b (fun h => ob (by omega)) ⟨by omega, by omega⟩ a
  have p1 := P y g (by omega)
  have p2 := P _ p1.2.1 (by omega)
  have q3 := Q _ p2.2.1 (by omega)
  have q4 := Q _ q3.2.1 (by omega)
  have r2 := Q _ p1.2.1 (by omega)
  have r3 := P _ r2.2.1 (by omega)
  have r4 := Q _ r3.2.1 (by omega)
  have e : y + b * (2 * del a) + b * (2 * del a) + a * (2 * del (-(b:Int))) + a * (2 * del (-(b:Int))) = y + dr a b := by
    unfold dr; omega
  refine ⟨?_, ?_, ?_⟩
  · unfold bU; rw [srun_app, srun_app, srun_app, p1.1, p2.1, q3.1, q4.1, e]
  · unfold bV; rw [srun_app, srun_app, srun_app, p1.1, r2.1, r3.1, r4.1]; unfold dr; omega
  · rw [← e]; exact q4.2.1

theorem block_low (a b : Nat) (y : Int) (h : y + (rm a b : Nat) ≤ 0) :
    srun (bU a b) y = y ∧ srun (bV a b) y = y := by
  unfold rm at h
  have P := rp_low (a:Int) a (by omega) b
  have Q := rp_low (-(b:Int)) b (by omega) a
  have c : (b:Int) * (2 * a) = 2 * ((b * a : Nat) : Int) := by rw [Int.natCast_mul, Int.mul_left_comm]
  have d : (a:Int) * (2 * -(b:Int)) = - (2 * ((b * a : Nat) : Int)) := by
    rw [Int.mul_left_comm, Int.mul_neg, Int.mul_comm (a:Int), Int.natCast_mul]; omega
  have l : 2 * (b * a) ≤ b * (2 * a + 2) := by
    rw [Nat.mul_add, Nat.mul_left_comm]; omega
  rw [c] at P; rw [d] at Q
  have m0 : 0 ≤ ((b * a : Nat) : Int) := Int.natCast_nonneg _
  have p1 := P y (by omega)
  have p2 := P (y + 2 * ((b * a : Nat) : Int)) (by omega)
  have q3 := Q (y + 2 * ((b * a : Nat) : Int) + 2 * ((b * a : Nat) : Int)) (by omega)
  have q4 := Q (y + 2 * ((b * a : Nat) : Int)) (by omega)
  have e1 : ∀ z : Int, y + z + z + -z = y + z := fun z => by omega
  have e2 : ∀ z : Int, y + z + -z = y := fun z => by omega
  constructor
  · unfold bU
    rw [srun_app, srun_app, srun_app, p1, p2, q3, e1, q4, e2]
  · unfold bV
    rw [srun_app, srun_app, srun_app, p1, q4, e2, p1, q4, e2]

theorem wd_low (a b k : Nat) : ∀ n (y : Int), y + (rm a b : Nat) ≤ 0 → srun (wd a b k n) y = y := by
  induction k with
  | zero => exact fun _ _ _ => rfl
  | succ k ih =>
    intro n y h
    have := block_low a b y h
    rw [wd, srun_app]
    split
    · rw [this.1, ih _ _ h]
    · rw [this.2, ih _ _ h]

theorem wd_high (a b M : Nat) (O : Prop) (oa : Imp (a % 2 = 1) O) (ob : Imp (b % 2 = 1) O) (hM : -(M:Int) ≤ dr a b) (k : Nat) :
    ∀ n (y : Int), G O y → (rm a b + k * M : Nat) < y → srun (wd a b k n) y = y + k * dr a b := by
  induction k with
  | zero => intro n y _ _; simp only [wd, srun]; omega
  | succ k ih =>
    intro n y g h
    have q : (k + 1) * M = k * M + M := Nat.succ_mul _ _
    have r : ((k + 1 : Nat) : Int) * dr a b = k * dr a b + dr a b := by rw [Int.natCast_add, Int.add_mul]; omega
    have b' := block_high a b O oa ob y g (by omega)
    have i := ih (n/2) _ b'.2.2 (by omega)
    rw [wd, srun_app, r]
    split
    · rw [b'.1, i]; omega
    · rw [b'.2.1, i]; omega

/-- a first letter that puts every high legal seed on the common grid -/
theorem lead (a b : Nat) : ∃ c : Int, (c = a ∨ c = -(b:Int)) ∧
    ∀ x : Int, Legal x → (a + b : Nat) < x → G (a % 2 = 1 ∨ b % 2 = 1) (R (x + c)) ∧ x - (a + b : Nat) - 1 ≤ R (x + c) := by
  by_cases o : a % 2 = 1
  · refine ⟨a, Or.inl rfl, fun x h l => ?_⟩
    have := R_cases (x + a); unfold Legal at h
    exact ⟨⟨by omega, fun _ => by omega⟩, by omega⟩
  · refine ⟨-(b:Int), Or.inr rfl, fun x h l => ?_⟩
    have := R_cases (x + -(b:Int)); unfold Legal at h
    exact ⟨⟨by omega, fun k => by have : b % 2 = 1 := k.elim (fun z => (o z).elim) id
                                  omega⟩, by omega⟩

/-- two of the 2^k words agree on the finite middle window, hence everywhere -/
theorem mixed_collision (a b : Nat) (a0 : 0 < a) (b0 : 0 < b) : ∃ w v : List Int,
    (∀ x, x ∈ w → x = a ∨ x = -(b:Int)) ∧ (∀ x, x ∈ v → x = a ∨ x = -(b:Int)) ∧
    w.length = v.length ∧ w ≠ v ∧ ∀ x : Int, Legal x → srun w x = srun v x := by
  obtain ⟨c, hc, L⟩ := lead a b
  let O := a % 2 = 1 ∨ b % 2 = 1
  let K := rm a b + a + b + 2
  let D := dr a b
  let M := (-D).toNat
  have hM : -(M:Int) ≤ dr a b := by show -((-dr a b).toNat : Int) ≤ dr a b; omega
  let f : Nat → Nat → Int → Int := fun k n x => srun (c :: wd a b k n) x
  have cb : -((a + b : Nat) : Int) ≤ c ∧ c ≤ (a + b : Nat) := by rcases hc with h | h <;> constructor <;> omega
  have lo : ∀ k n (x : Int), x + K ≤ 0 → f k n x = x + c := by
    intro k n x h
    show srun (wd a b k n) (R (x + c)) = _
    have hK : K = rm a b + a + b + 2 := rfl
    rw [R_nonpos _ (by omega), wd_low _ _ _ _ _ (by omega)]
  have hi : ∀ k n (x : Int), Legal x → (K + k * M : Nat) ≤ x → f k n x = R (x + c) + k * D := by
    intro k n x l h
    have hK : K = rm a b + a + b + 2 := rfl
    have t := L x l (by omega)
    exact wd_high a b M O (fun h => Or.inl h) (fun h => Or.inr h) hM k n _ t.1 (by omega)
  have mono : ∀ k n {x y : Int}, x ≤ y → f k n x ≤ f k n y := fun k n _ _ h => srun_mono _ h
  -- it is enough to agree on -K + i, i < 2K + 2 + k M
  have finish : ∀ k n m, n < m → m < 2 ^ k → (∀ i, i < 2 * K + 2 + k * M → f k n (-(K:Int) + i) = f k m (-(K:Int) + i)) →
      ∃ w v : List Int, (∀ x, x ∈ w → x = a ∨ x = -(b:Int)) ∧ (∀ x, x ∈ v → x = a ∨ x = -(b:Int)) ∧
        w.length = v.length ∧ w ≠ v ∧ ∀ x : Int, Legal x → srun w x = srun v x := by
    intro k n m l h s
    have inn : ∀ n x, x ∈ c :: wd a b k n → x = a ∨ x = -(b:Int) := by
      intro n x hx
      rcases List.mem_cons.mp hx with e | e
      · rw [e]; exact hc
      · exact wd_in (A := fun x => x = a ∨ x = -(b:Int)) a b (Or.inl rfl) (Or.inr rfl) k n x e
    refine ⟨c :: wd a b k n, c :: wd a b k m, inn n, inn m,
      by rw [List.length_cons, List.length_cons, wd_len a b k n m], ?_, ?_⟩
    · intro e
      have := wd_inj a b a0 b0 k n m (by omega) h (List.cons.inj e).2
      omega
    · intro x hx
      show f k n x = f k m x
      by_cases p : x + K ≤ 0
      · rw [lo _ _ _ p, lo _ _ _ p]
      by_cases q : (K + k * M : Nat) ≤ x
      · rw [hi _ _ _ hx q, hi _ _ _ hx q]
      · have t := s (x + K).toNat (by omega)
        have e : -(K:Int) + ((x + K).toNat : Nat) = x := by omega
        rwa [e] at t
  -- a legal top seed for each k
  have top : ∀ k n, f k n ((2 * (K + k * M) : Nat) : Int) = R ((2 * (K + k * M) : Nat) + c) + k * D :=
    fun k n => hi k n _ (Or.inr (by omega)) (by omega)
  have bot : ∀ k n, f k n (-(K:Int)) = -(K:Int) + c := fun k n => lo k n _ (by omega)
  by_cases s : 0 ≤ D
  · -- number of seeds fixed, values linear in k
    have M0 : M = 0 := by show (-D).toNat = 0; omega
    let N := 2 * K + 1
    obtain ⟨k, big⟩ := poly_exp D.toNat (6 * K + 6) N
    have cD : ((D.toNat * k : Nat) : Int) = k * D := by
      rw [Int.natCast_mul, Int.toNat_of_nonneg s, Int.mul_comm]
    have kM : k * M = 0 := by rw [M0, Nat.mul_zero]
    have rng : ∀ n i, i < N + 1 → 0 ≤ f k n (-(K:Int) + i) + 2 * K ∧ f k n (-(K:Int) + i) + 2 * K < (D.toNat * k + (6 * K + 6) : Nat) := by
      intro n i hi'
      have hK : K = rm a b + a + b + 2 := rfl
      have hN : N = 2 * K + 1 := rfl
      have b1 := mono k n (show -(K:Int) ≤ -(K:Int) + i by omega)
      have b2 := mono k n (show -(K:Int) + i ≤ ((2 * (K + k * M) : Nat) : Int) by omega)
      rw [bot] at b1; rw [top] at b2
      have r := R_cases (((2 * (K + k * M) : Nat) : Int) + c)
      constructor <;> omega
    obtain ⟨n, m, l, h, e⟩ := tables (fun n i => if i < N + 1 then (f k n (-(K:Int) + i) + 2 * K).toNat else 0)
      (D.toNat * k + (6 * K + 6)) (N + 1) (2 ^ k) (by
        intro n i hi'
        have r := rng n i hi'
        show (if i < N + 1 then _ else 0) < _
        rw [ite_eq_left hi']; omega) big
    refine finish k n m l h fun i hi' => ?_
    have hN : N = 2 * K + 1 := rfl
    have i1 : i < N + 1 := by omega
    have t : (if i < N + 1 then (f k n (-(K:Int) + i) + 2 * K).toNat else 0) =
      (if i < N + 1 then (f k m (-(K:Int) + i) + 2 * K).toNat else 0) := e i i1
    rw [ite_eq_left i1, ite_eq_left i1] at t
    have r1 := rng n i i1; have r2 := rng m i i1
    omega
  · -- values fixed, number of seeds linear in k: count seeds below each value
    have MD : (M:Int) = -D := by show ((-D).toNat : Int) = -D; omega
    let N := 6 * K + 5
    obtain ⟨k, big⟩ := poly_exp M (2 * K + 3) N
    let S := 2 * K + 2 + k * M
    let F : Nat → Nat → Int := fun n i => f k n (-(K:Int) + i)
    have kD : ((k * M : Nat) : Int) = -(k * D) := by rw [Int.natCast_mul, MD, Int.mul_neg]
    have mF : ∀ n i j, i ≤ j → F n i ≤ F n j := fun n i j h => mono k n (by omega)
    have rng : ∀ n i, i < S → 0 ≤ F n i + 2 * K ∧ F n i + 2 * K < (N + 1 : Nat) := by
      intro n i hi'
      have hK : K = rm a b + a + b + 2 := rfl
      have hN : N = 6 * K + 5 := rfl
      have hS : S = 2 * K + 2 + k * M := rfl
      have b1 := mono k n (show -(K:Int) ≤ -(K:Int) + i by omega)
      let y : Nat := K + k * M + (K + k * M) % 2 + 2
      have hy : y = K + k * M + (K + k * M) % 2 + 2 := rfl
      have b2 := mono k n (show -(K:Int) + i ≤ (y : Int) by omega)
      rw [bot] at b1
      rw [hi k n (y:Int) (Or.inr (by omega)) (by omega)] at b2
      have r := R_cases ((y : Int) + c)
      show 0 ≤ f k n (-(K:Int) + i) + 2 * K ∧ f k n (-(K:Int) + i) + 2 * K < (N + 1 : Nat)
      constructor <;> omega
    obtain ⟨n, m, l, h, e⟩ := tables (fun n v => cnt (F n) ((v:Int) - 2 * K) S) (M * k + (2 * K + 3)) (N + 1) (2 ^ k) (by
        intro n v _
        have := cnt_le (F n) ((v:Int) - 2 * K) S
        have hS : S = 2 * K + 2 + k * M := rfl
        have mc := Nat.mul_comm M k
        show cnt (F n) ((v:Int) - 2 * K) S < _
        omega) big
    refine finish k n m l h fun i hi' => ?_
    have at' : ∀ z : Int, 0 ≤ z + 2 * K → z + 2 * K < (N + 1 : Nat) → cnt (F n) z S = cnt (F m) z S := by
      intro z z0 z1
      have t := e (z + 2 * K).toNat (by omega)
      have q : (((z + 2 * K).toNat : Nat) : Int) - 2 * K = z := by omega
      have t' : cnt (F n) ((((z + 2 * K).toNat : Nat) : Int) - 2 * K) S = cnt (F m) ((((z + 2 * K).toNat : Nat) : Int) - 2 * K) S := t
      rwa [q] at t'
    have r1 := rng n i hi'; have r2 := rng m i hi'
    have x1 := rows (F n) (F m) S (mF n) (mF m) i hi' (at' _ r2.1 r2.2)
    have x2 := rows (F m) (F n) S (mF m) (mF n) i hi' (at' _ r1.1 r1.2).symm
    show F n i = F m i
    omega
end RneFree.Sg
