/-
EIM-1 as raw pulses: the kernel-checked part. Core Lean only, no Mathlib.
  Wire    the dot wire carries exactly the bits it is given, merges other arrivals, and one parity bit catches every single flip
  Banks   what 32 banks can and cannot do for 32 lanes at stride s
  Clock   slack does not change under retiming
-/
namespace BareChip

/-! ### Pigeonhole -/

/-- `n + 1` values below `n` repeat. -/
theorem pigeon : ∀ (n : Nat) (f : Nat → Nat), (∀ i, i ≤ n → f i < n) → ∃ i j, i < j ∧ j ≤ n ∧ f i = f j := by
  intro n
  induction n with
  | zero => exact fun f h => absurd (h 0 (Nat.le_refl 0)) (Nat.not_lt_zero _)
  | succ n ih =>
    intro f h
    rcases Classical.em (∃ i, i ≤ n ∧ f i = f (n + 1)) with ⟨i, hi, e⟩ | hno
    · exact ⟨i, n + 1, by omega, Nat.le_refl _, e⟩
    · have ne : ∀ i, i ≤ n → f i ≠ f (n + 1) := fun i hi e => hno ⟨i, hi, e⟩
      have top := h (n + 1) (Nat.le_refl _)
      obtain ⟨i, j, hij, hj, e⟩ := ih (fun i => if f i = n then f (n + 1) else f i) (by
        intro i hi
        have a := h i (by omega)
        have b := ne i hi
        show (if f i = n then f (n + 1) else f i) < n
        split <;> omega)
      have bi := ne i (by omega)
      have bj := ne j hj
      refine ⟨i, j, hij, by omega, ?_⟩
      split at e <;> split at e <;> omega

/-! ### Wire -/
namespace Wire

/-- Queue `q`, one unit served per slot, a dot when the server is busy. -/
def dots : Nat → List Nat → List Bool
  | _, [] => []
  | q, a :: as => decide (0 < q + a) :: dots (q + a - 1) as

/-- The dot wire is NRZ: send each bit as an arrival of size 0 or 1 and the same bits come out. -/
theorem dots_bits (w : List Bool) : dots 0 (w.map fun b => cond b 1 0) = w := by
  induction w with
  | nil => rfl
  | cons b w ih => cases b <;> simpa [dots] using ih

/-- One dot per slot, so `n` slots never carry more than `n` bits. -/
theorem dots_length (q : Nat) (as : List Nat) : (dots q as).length = as.length := by
  induction as generalizing q with
  | nil => rfl
  | cons a as ih => simp [dots, ih]

/-- A burst of two then nothing looks like two single arrivals: burst sizes above one are erased. -/
theorem dots_merge (q : Nat) (as : List Nat) : dots q (2 :: 0 :: as) = dots q (1 :: 1 :: as) := by
  have e : q + 2 - 1 + 0 - 1 = q + 1 - 1 + 1 - 1 := by omega
  have a : (0 < q + 2 - 1 + 0) = (0 < q + 1 - 1 + 1) := by apply propext; omega
  have b : (0 < q + 2) = (0 < q + 1) := by apply propext; omega
  simp only [dots, e, a, b]

def parity (w : List Bool) : Bool := w.foldr xor false

/-- One parity bit notices every single flip, at any length. -/
theorem parity_flip : ∀ (w : List Bool) (i : Nat) (h : i < w.length), parity (w.set i (!w[i])) = !parity w
  | [], i, h => absurd h (Nat.not_lt_zero i)
  | b :: w, 0, _ => by simp [parity]
  | b :: w, i + 1, h => by
    have ih := parity_flip w i (Nat.lt_of_succ_lt_succ h)
    simp only [parity, List.getElem_cons_succ, List.set_cons_succ, List.foldr_cons] at ih ⊢
    rw [ih]
    simp

end Wire

/-! ### Banks -/
namespace Banks

/-- `f` serves 32 lanes at stride `s` in one pass from every base. -/
def Free (f : Nat → Nat) (s : Nat) : Prop := ∀ b i j, i < j → j < 32 → f (b + s * i) ≠ f (b + s * j)

/-- One-pass strides force the map to repeat after 32 steps. -/
theorem free_period {f : Nat → Nat} (hf : ∀ x, f x < 32) {s : Nat} (h : Free f s) (x : Nat) : f (x + s * 32) = f x := by
  obtain ⟨i, j, hij, hj, e⟩ := pigeon 32 (fun i => f (x + s * i)) fun i _ => hf _
  rcases Nat.lt_or_ge j 32 with hj' | hj'
  · exact absurd e (h x i j hij hj')
  · have ej : j = 32 := by omega
    subst ej
    cases i with
    | zero => exact e.symm
    | succ i =>
      have a := h (x + s) i 31 (by omega) (by omega)
      have e1 : x + s + s * i = x + s * (i + 1) := by rw [Nat.mul_succ]; omega
      have e2 : x + s + s * 31 = x + s * 32 := by omega
      rw [e1, e2] at a
      exact absurd e a

/-- No map onto 32 banks serves two strides `s` and `2^t s` from every base. So each chain `m, 2m, 4m, ..` with `m` odd holds at most
one free stride: at most 512 of the strides `1 .. 1024`, and at most one power of two. -/
theorem one_per_chain {f : Nat → Nat} (hf : ∀ x, f x < 32) {s t : Nat} (ht : 0 < t) (h : Free f s) : ¬ Free f (2 ^ t * s) := by
  intro h'
  have p := free_period hf h
  rcases Nat.lt_or_ge t 5 with ht5 | ht5
  · have a := h' 0 0 (2 ^ (5 - t)) (Nat.two_pow_pos _) (Nat.pow_lt_pow_right (by decide) (by omega : 5 - t < 5))
    have e : 2 ^ t * s * 2 ^ (5 - t) = s * 32 := by
      have q : 2 ^ t * 2 ^ (5 - t) = 32 := by rw [← Nat.pow_add, show t + (5 - t) = 5 by omega]
      rw [Nat.mul_right_comm, q, Nat.mul_comm]
    rw [e, Nat.mul_zero, p 0] at a
    exact a rfl
  · have many : ∀ k, f (s * 32 * k) = f 0 := by
      intro k
      induction k with
      | zero => rfl
      | succ k ih => rw [Nat.mul_succ, p, ih]
    have a := h' 0 0 1 (by decide) (by decide)
    have e : 2 ^ t * s * 1 = s * 32 * 2 ^ (t - 5) := by
      have q : 2 ^ t = 32 * 2 ^ (t - 5) := by
        rw [show (32 : Nat) = 2 ^ 5 from rfl, ← Nat.pow_add, show 5 + (t - 5) = t by omega]
      rw [Nat.mul_one, q, Nat.mul_comm, Nat.mul_assoc]
    rw [Nat.zero_add, Nat.zero_add, Nat.mul_zero, e, many] at a
    exact a rfl

/-- The bound is attained: plain low-order banks are free at every odd stride, from every base. -/
theorem low_bits_free {s : Nat} (hs : s % 2 = 1) : Free (· % 32) s := by
  intro b i j hij hj e
  have key : ∀ r : Fin 32, ∀ d : Fin 32, r.val % 2 = 1 → 0 < d.val → (r.val * d.val) % 32 ≠ 0 := by decide +kernel
  have k := key ⟨s % 32, Nat.mod_lt _ (by decide)⟩ ⟨j - i, by omega⟩ (by simp only; omega) (by simp only; omega)
  apply k
  simp only [Nat.mod_mul_mod]
  have e3 : s * j = s * i + s * (j - i) := by rw [← Nat.mul_add, show i + (j - i) = j by omega]
  simp only [e3] at e
  omega

/-- An odd multiplier and an offset only rename the banks: `a x + b` collides exactly when `x` does. -/
theorem affine_same {a b x y : Nat} (ha : a % 2 = 1) : (a * x + b) % 32 = (a * y + b) % 32 ↔ x % 32 = y % 32 := by
  have key : ∀ r u v : Fin 32, r.val % 2 = 1 → (r.val * u.val) % 32 = (r.val * v.val) % 32 → u = v := by decide +kernel
  constructor
  · intro h
    have k := key ⟨a % 32, Nat.mod_lt _ (by decide)⟩ ⟨x % 32, Nat.mod_lt _ (by decide)⟩ ⟨y % 32, Nat.mod_lt _ (by decide)⟩
      (by simp only; omega) (by simp only [← Nat.mul_mod]; omega)
    exact Fin.mk.inj k
  · intro h
    rw [Nat.add_mod, Nat.mul_mod, h, ← Nat.mul_mod, ← Nat.add_mod]

/-- Which banks the 32 lanes hit, as a bit mask. -/
def hit (f : Nat → Nat) (s : Nat) : Nat := (List.range 32).foldl (fun m i => m ||| 1 <<< f (s * i)) 0

/-- Two shifts, two small multiplications: bank of `x` for digit skew `(a, b)`. -/
def skew (a b x : Nat) : Nat := (x + a * (x / 32) + b * (x / 1024)) % 32

/-- Every odd digit skew serves all strides `1, 2, 4, .., 1024` in one pass from an aligned base. Golden constants are not needed. -/
theorem skew_powers : ∀ (a b : Fin 16) (k : Fin 11), hit (skew (2 * a.val + 1) (2 * b.val + 1)) (2 ^ k.val) = 2 ^ 32 - 1 := by
  decide +kernel

/-- The v2.1 XOR swizzle does not: it is free at stride 32, not at 64, and at stride 1024 every lane hits bank 0. -/
theorem xor_wall : hit (fun x => (x ^^^ x / 32) % 32) 32 = 2 ^ 32 - 1 ∧ hit (fun x => (x ^^^ x / 32) % 32) 64 ≠ 2 ^ 32 - 1 ∧
    hit (fun x => (x ^^^ x / 32) % 32) 1024 = 1 := by decide +kernel

/-- The golden hash puts all 32 lanes of stride 610 = F_15 in one bank. -/
theorem golden_610 : hit (fun x => x * 0x9E3779B9 % 2 ^ 32 / 2 ^ 27) 610 = 1 := by decide +kernel

/-- Bank of `x` under rotation by `K / M`: the top five bits of the fractional part. -/
def rot (K M x : Nat) : Nat := 32 * (K * x % M) / M

/-- **No rotation escapes.** For every multiplier `K` and modulus `M` some stride from 1 to 1024 sends lanes 1 to 31 to one bank. -/
theorem rotation_wall (K : Nat) {M : Nat} (hM : 0 < M) :
    ∃ s, 0 < s ∧ s ≤ 1024 ∧ ((∀ i, i < 32 → rot K M (s * i) = 0) ∨ (∀ i, 0 < i → i < 32 → rot K M (s * i) = 31)) := by
  obtain ⟨p, q, hpq, hq, e⟩ := pigeon 1024 (fun j => 1024 * (K * j % M) / M) (by
    intro j _
    have a := Nat.mod_lt (K * j) hM
    exact (Nat.div_lt_iff_lt_mul hM).mpr (by omega))
  have hx := Nat.mod_lt (K * p) hM
  have hy := Nat.mod_lt (K * q) hM
  -- the two points are closer than M / 1024
  have close : ∀ u v : Nat, 1024 * u / M = 1024 * v / M → 1024 * u < 1024 * v + M := by
    intro u v h
    have a := Nat.lt_mul_div_succ (1024 * u) hM
    have b := Nat.mul_div_le (1024 * v) M
    rw [h, Nat.mul_add] at a
    omega
  have c1 := close _ _ e
  have c2 := close _ _ e.symm
  have dp := Nat.div_add_mod (K * p) M
  have dq := Nat.div_add_mod (K * q) M
  have split : K * q = K * p + K * (q - p) := by rw [← Nat.mul_add, show p + (q - p) = q by omega]
  refine ⟨q - p, by omega, by omega, ?_⟩
  rcases Nat.le_total (K * p % M) (K * q % M) with hle | hle
  · -- stride moves forward by d
    left
    intro i hi
    obtain ⟨d, hd⟩ : ∃ d, d = K * q % M - K * p % M := ⟨_, rfl⟩
    have hd1 : 1024 * d < M := by omega
    have ez : K * (q - p) = d + M * (K * q / M - K * p / M) := by
      have m : K * p / M ≤ K * q / M := Nat.div_le_div_right (by omega)
      rw [Nat.mul_sub M]
      have := Nat.mul_le_mul_left M m
      omega
    have di : d * i ≤ d * 31 := Nat.mul_le_mul_left d (by omega)
    have em : K * ((q - p) * i) % M = d * i := by
      rw [← Nat.mul_assoc, ez, Nat.add_mul, Nat.mul_assoc, Nat.add_mul_mod_self_left]
      exact Nat.mod_eq_of_lt (by omega)
    unfold rot
    rw [em]
    exact Nat.div_eq_of_lt (by omega)
  · rcases Nat.eq_or_lt_of_le hle with heq | hlt
    · left
      intro i _
      have ez : K * (q - p) = M * (K * q / M - K * p / M) := by
        have m : K * p / M ≤ K * q / M := Nat.div_le_div_right (by omega)
        rw [Nat.mul_sub M]
        have := Nat.mul_le_mul_left M m
        omega
      unfold rot
      rw [← Nat.mul_assoc, ez, Nat.mul_assoc, Nat.mul_mod_right, Nat.mul_zero, Nat.zero_div]
    · -- stride moves back by d
      right
      intro i hi0 hi
      obtain ⟨d, hd⟩ : ∃ d, d = K * p % M - K * q % M := ⟨_, rfl⟩
      have hd1 : 1024 * d < M := by omega
      have m : K * p / M + 1 ≤ K * q / M := by
        rcases Nat.lt_or_ge (K * p / M) (K * q / M) with h | h
        · exact h
        · have := Nat.mul_le_mul_left M h
          omega
      have ez : K * (q - p) + d = M * (K * q / M - K * p / M) := by
        rw [Nat.mul_sub M]
        have := Nat.mul_le_mul_left M m
        rw [Nat.mul_add] at this
        omega
      obtain ⟨c, hc⟩ : ∃ c, K * q / M - K * p / M = c + 1 := ⟨K * q / M - K * p / M - 1, by omega⟩
      have di : d * i ≤ d * 31 := Nat.mul_le_mul_left d (by omega)
      have dp' : 0 < d * i := Nat.mul_pos (by omega) hi0
      obtain ⟨k, hk⟩ : ∃ k, (c + 1) * i = k + 1 := ⟨(c + 1) * i - 1, by
        have : 0 < (c + 1) * i := Nat.mul_pos (Nat.succ_pos c) hi0
        omega⟩
      have ei : K * ((q - p) * i) + d * i = M * (k + 1) := by
        rw [← Nat.mul_assoc, ← Nat.add_mul, ez, hc, Nat.mul_assoc, hk]
      have em : K * ((q - p) * i) % M = M - d * i := by
        have e4 : K * ((q - p) * i) = (M - d * i) + M * k := by
          rw [Nat.mul_add] at ei
          omega
        rw [e4, Nat.add_mul_mod_self_left]
        exact Nat.mod_eq_of_lt (by omega)
      unfold rot
      rw [em]
      apply Nat.div_eq_of_lt_le <;> omega

/-! A map that is free at every stride from base 0. -/

/-- How often `p` divides `n`. -/
def val (p : Nat) (n : Nat) : Nat :=
  if h : 1 < p ∧ 0 < n ∧ n % p = 0 then val p (n / p) + 1 else 0
termination_by n
decreasing_by exact Nat.div_lt_self h.2.1 h.1

theorem val_mul_self {p n : Nat} (hp : 1 < p) (hn : 0 < n) : val p (p * n) = val p n + 1 := by
  rw [val, dite_eq_left ⟨hp, Nat.mul_pos (by omega) hn, Nat.mul_mod_right p n⟩, Nat.mul_div_cancel_left n (by omega)]

theorem val_of_not {p n : Nat} (h : n % p ≠ 0) : val p n = 0 := by
  rw [val, dite_eq_right fun q => h q.2.2]

/-- `p` divides a product only through a factor. -/
def Prime' (p : Nat) : Prop := 1 < p ∧ ∀ a b, a % p ≠ 0 → b % p ≠ 0 → a * b % p ≠ 0

theorem val_mul {p : Nat} (hp : Prime' p) : ∀ n a b, a + b ≤ n → 0 < a → 0 < b → val p (a * b) = val p a + val p b := by
  intro n
  induction n with
  | zero => intro a b h ha; omega
  | succ n ih =>
    intro a b h ha hb
    rcases Nat.eq_zero_or_pos (a % p) with h1 | h1
    · obtain ⟨c, rfl⟩ := Nat.dvd_of_mod_eq_zero h1
      have hc : 0 < c := Nat.pos_of_mul_pos_left ha
      have lt : c < p * c := (Nat.lt_mul_iff_one_lt_left hc).mpr hp.1
      rw [Nat.mul_assoc, val_mul_self hp.1 (Nat.mul_pos hc hb), val_mul_self hp.1 hc, ih c b (by omega) hc hb]
      omega
    · rcases Nat.eq_zero_or_pos (b % p) with h2 | h2
      · obtain ⟨c, rfl⟩ := Nat.dvd_of_mod_eq_zero h2
        have hc : 0 < c := Nat.pos_of_mul_pos_left hb
        have lt : c < p * c := (Nat.lt_mul_iff_one_lt_left hc).mpr hp.1
        rw [Nat.mul_left_comm, val_mul_self hp.1 (Nat.mul_pos ha hc), val_mul_self hp.1 hc, ih a c (by omega) ha hc]
        omega
      · rw [val_of_not (hp.2 a b (by omega) (by omega)), val_of_not (by omega), val_of_not (by omega)]

theorem prime_of_table {p : Nat} (h1 : 1 < p) (h : ∀ a b : Fin p, a.val ≠ 0 → b.val ≠ 0 → a.val * b.val % p ≠ 0) : Prime' p :=
  ⟨h1, fun a b ha hb => by
    have k := h ⟨a % p, Nat.mod_lt _ (by omega)⟩ ⟨b % p, Nat.mod_lt _ (by omega)⟩ ha hb
    simpa only [← Nat.mul_mod] using k⟩

/-- Weighted prime exponents: a logarithm with values mod 31. -/
def plog (n : Nat) : Nat :=
  val 2 n + 5 * val 3 n + 12 * val 5 n + 20 * val 7 n + 26 * val 11 n + 28 * val 13 n + 9 * val 17 n + 16 * val 19 n + 19 * val 23 n +
    23 * val 29 n + 30 * val 31 n

theorem plog_mul {a b : Nat} (ha : 0 < a) (hb : 0 < b) : plog (a * b) = plog a + plog b := by
  have v : ∀ p, Prime' p → val p (a * b) = val p a + val p b := fun p hp => val_mul hp (a + b) a b (Nat.le_refl _) ha hb
  unfold plog
  rw [v 2 (prime_of_table (by decide) (by decide +kernel)), v 3 (prime_of_table (by decide) (by decide +kernel)),
    v 5 (prime_of_table (by decide) (by decide +kernel)), v 7 (prime_of_table (by decide) (by decide +kernel)),
    v 11 (prime_of_table (by decide) (by decide +kernel)), v 13 (prime_of_table (by decide) (by decide +kernel)),
    v 17 (prime_of_table (by decide) (by decide +kernel)), v 19 (prime_of_table (by decide) (by decide +kernel)),
    v 23 (prime_of_table (by decide) (by decide +kernel)), v 29 (prime_of_table (by decide) (by decide +kernel)),
    v 31 (prime_of_table (by decide) (by decide +kernel))]
  omega

theorem plog_table : ∀ i j : Fin 32, 0 < i.val → 0 < j.val → plog i.val % 31 = plog j.val % 31 → i = j := by decide +kernel

/-- 31 banks for the logarithm, one for address 0. -/
def perfect (n : Nat) : Nat := if n = 0 then 31 else plog n % 31

/-- **All strides at once, from base 0.** 32 banks serve 32 lanes in one pass at every stride `s ≥ 1`, with no upper limit on `s`. -/
theorem perfect_free {s : Nat} (hs : 0 < s) : (∀ x, perfect x < 32) ∧ ∀ i j, i < j → j < 32 → perfect (s * i) ≠ perfect (s * j) := by
  constructor
  · intro x
    unfold perfect
    split <;> omega
  · intro i j hij hj e
    have pj : 0 < s * j := Nat.mul_pos hs (by omega)
    unfold perfect at e
    rw [ite_eq_right (by omega : ¬ s * j = 0)] at e
    rcases Nat.eq_zero_or_pos i with rfl | hi
    · rw [Nat.mul_zero, ite_eq_left rfl] at e
      omega
    · have pi := Nat.mul_pos hs hi
      rw [ite_eq_right (by omega : ¬ s * i = 0), plog_mul hs hi, plog_mul hs (by omega : 0 < j)] at e
      have k := plog_table ⟨i, by omega⟩ ⟨j, hj⟩ hi (by simp only; omega) (by simp only; omega)
      have := Fin.mk.inj k
      omega

end Banks

/-! ### Clock -/
namespace Clock

/-- Slack of an edge `u → v` with delay `c` and `w` registers, in a schedule `t` of period `P`. -/
def slack (P : Int) (tu tv c w : Int) : Int := tv - tu - c + P * w

/-- Moving registers by `r` and shifting the schedule by `P r` leaves every slack alone. So anything computed from slack
(tight edges, `det L`, lift distances) is the same for all retimings of a circuit and cannot choose between them. -/
theorem slack_retime (P tu tv c w ru rv : Int) :
    slack P (tu - P * ru) (tv - P * rv) c (w + rv - ru) = slack P tu tv c w := by
  unfold slack
  rw [Int.mul_sub, Int.mul_add]
  omega

/-- One late source: the lift `(h - d)₊` meets every edge constraint when `d` obeys the triangle inequality for slack. -/
theorem lift_feasible {h du dv s : Int} (tri : dv ≤ du + s) (hs : 0 ≤ s) : max 0 (h - du) - s ≤ max 0 (h - dv) := by omega

end Clock
end BareChip

#print axioms BareChip.pigeon
#print axioms BareChip.Wire.dots_bits
#print axioms BareChip.Wire.dots_length
#print axioms BareChip.Wire.dots_merge
#print axioms BareChip.Wire.parity_flip
#print axioms BareChip.Banks.free_period
#print axioms BareChip.Banks.one_per_chain
#print axioms BareChip.Banks.low_bits_free
#print axioms BareChip.Banks.affine_same
#print axioms BareChip.Banks.skew_powers
#print axioms BareChip.Banks.xor_wall
#print axioms BareChip.Banks.golden_610
#print axioms BareChip.Banks.rotation_wall
#print axioms BareChip.Banks.val_mul_self
#print axioms BareChip.Banks.val_of_not
#print axioms BareChip.Banks.val_mul
#print axioms BareChip.Banks.prime_of_table
#print axioms BareChip.Banks.plog_mul
#print axioms BareChip.Banks.plog_table
#print axioms BareChip.Banks.perfect_free
#print axioms BareChip.Clock.slack_retime
#print axioms BareChip.Clock.lift_feasible
