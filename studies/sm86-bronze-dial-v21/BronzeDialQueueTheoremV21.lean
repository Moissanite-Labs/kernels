/-!
Bronze Dial v2.1: copy queue, byte-parameterized knee, bank swizzle, double buffering, wait_group schedule safety.
Core `Init` only, no imports. Checked with leanprover/lean4 v4.37.1: `lean BronzeDialQueueTheoremV21.lean`.

Carried over from v2
(a) `Queue`    tile law `f (i+1) ≥ f i + g`, `f (i+b) ≥ f i + L`: closed form, optimality, monotonicity in `b`, exact knee
(b) `Banks`    a full warp of `2^k` lanes is conflict-free iff the stride is odd; every bank is hit
(c) `Sched`    the emitted read / wait_group / sink sequence completes, and no reachable state breaks a slot or credit bound
New in v2.1
(d) `Knee`     Theorem 3: the knee is `⌈L R / S⌉` for `S`-byte tiles at `R` bytes per cycle, and it scales as `1 / S`
(e) `Swizzle`  Theorem 4: `bank = col ^^^ row` on 32 banks. Conflict-free for strides 1..32, and exactly there among powers of two
(f) `Buffer`   Theorem 5: two buffers give the load vector `[1, 2, .., 2, 1]` without hazard iff lead ≥ 1 and lag ≤ b - 1
-/

namespace BronzeDial

/-! ### (a) Saturated queue -/
namespace Queue

/-- `f i` is the finish time of copy `i`, measured from the finish of copy 0. `g` drain interval, `L` slot hold time. -/
structure Feasible (L g b : Nat) (f : Nat → Nat) : Prop where
  drain : ∀ i, f i + g ≤ f (i + 1)
  hold : ∀ i, f i + L ≤ f (i + b)

/-- The closed form: latency-bound below the knee, drain-bound above it. -/
def finish (L g b i : Nat) : Nat := if b * g ≤ L then L * (i / b) + g * (i % b) else g * i

/-- Least depth whose copies cover the hold time, `⌈L / g⌉`. -/
def sat (L g : Nat) : Nat := (L + g - 1) / g

theorem finish_low {L g b : Nat} (hc : b * g ≤ L) (i : Nat) :
    finish L g b i = L * (i / b) + g * (i % b) := by
  unfold finish
  rw [ite_eq_left hc]

theorem finish_high {L g b : Nat} (hc : ¬ b * g ≤ L) (i : Nat) : finish L g b i = g * i := by
  unfold finish
  rw [ite_eq_right hc]

theorem chain_drain {L g b : Nat} {f : Nat → Nat} (h : Feasible L g b f) (i k : Nat) :
    f i + g * k ≤ f (i + k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have s := h.drain (i + k)
    have e : g * (k + 1) = g * k + g := Nat.mul_succ g k
    have e2 : i + (k + 1) = i + k + 1 := by omega
    rw [e, e2]
    omega

theorem chain_hold {L g b : Nat} {f : Nat → Nat} (h : Feasible L g b f) (j : Nat) :
    L * j ≤ f (b * j) := by
  induction j with
  | zero => simp
  | succ j ih =>
    have s := h.hold (b * j)
    have e : L * (j + 1) = L * j + L := Nat.mul_succ L j
    have e2 : b * (j + 1) = b * j + b := Nat.mul_succ b j
    rw [e, e2]
    omega

/-- Lower bound: every feasible timeline finishes copy `i` no earlier than the closed form. -/
theorem finish_le {L g b : Nat} {f : Nat → Nat} (h : Feasible L g b f) (i : Nat) :
    finish L g b i ≤ f i := by
  by_cases hc : b * g ≤ L
  · rw [finish_low hc]
    have a := chain_hold h (i / b)
    have c := chain_drain h (b * (i / b)) (i % b)
    rw [Nat.div_add_mod i b] at c
    omega
  · rw [finish_high hc]
    have c := chain_drain h 0 i
    rw [Nat.zero_add] at c
    omega

/-- The closed form is itself feasible, so it is the exact optimum for every copy simultaneously. -/
theorem finish_feasible (L g b : Nat) (hb : 0 < b) : Feasible L g b (finish L g b) := by
  by_cases hc : b * g ≤ L
  · constructor
    · intro i
      rw [finish_low hc i, finish_low hc (i + 1)]
      have hr : i % b < b := Nat.mod_lt i hb
      have hi : b * (i / b) + i % b = i := Nat.div_add_mod i b
      by_cases hs : i % b + 1 < b
      · have e : i + 1 = i % b + 1 + b * (i / b) := by omega
        have q : (i + 1) / b = i / b := by
          rw [e, Nat.add_mul_div_left _ _ hb, Nat.div_eq_of_lt hs, Nat.zero_add]
        have m : (i + 1) % b = i % b + 1 := by
          rw [e, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]
        have eg : g * (i % b + 1) = g * (i % b) + g := Nat.mul_succ g (i % b)
        rw [q, m, eg]
        omega
      · have hl : i % b + 1 = b := by omega
        have e : i + 1 = b * (i / b + 1) := by
          have t : b * (i / b + 1) = b * (i / b) + b := Nat.mul_succ b (i / b)
          omega
        have q : (i + 1) / b = i / b + 1 := by rw [e, Nat.mul_div_cancel_left _ hb]
        have m : (i + 1) % b = 0 := by rw [e, Nat.mul_mod_right]
        have eL : L * (i / b + 1) = L * (i / b) + L := Nat.mul_succ L (i / b)
        have eg : g * (i % b + 1) = g * (i % b) + g := Nat.mul_succ g (i % b)
        rw [hl, Nat.mul_comm g b] at eg
        rw [q, m, eL, Nat.mul_zero]
        omega
    · intro i
      have eL : L * (i / b + 1) = L * (i / b) + L := Nat.mul_succ L (i / b)
      have q : (i + b) / b = i / b + 1 := Nat.add_div_right i hb
      have m : (i + b) % b = i % b := Nat.add_mod_right i b
      rw [finish_low hc i, finish_low hc (i + b), q, m, eL]
      omega
  · constructor
    · intro i
      have e : g * (i + 1) = g * i + g := Nat.mul_succ g i
      rw [finish_high hc i, finish_high hc (i + 1)]
      omega
    · intro i
      have e : g * (i + b) = g * i + g * b := Nat.mul_add g i b
      rw [finish_high hc i, finish_high hc (i + b), e, Nat.mul_comm g b]
      omega

theorem Feasible.weaken {L g b b' : Nat} {f : Nat → Nat} (h : Feasible L g b f) (hbb : b ≤ b') :
    Feasible L g b' f := by
  refine ⟨h.drain, fun i => ?_⟩
  have a := h.hold i
  have c := chain_drain h (i + b) (b' - b)
  have e : i + b + (b' - b) = i + b' := by omega
  rw [e] at c
  exact Nat.le_trans a (Nat.le_trans (Nat.le_add_right _ _) c)

/-- More slots never delay any copy. -/
theorem finish_antitone (L g : Nat) {b b' : Nat} (hb : 0 < b) (hbb : b ≤ b') (i : Nat) :
    finish L g b' i ≤ finish L g b i :=
  finish_le ((finish_feasible L g b hb).weaken hbb) i

/-- Throughput bound: no slot count beats the drain rate. -/
theorem drain_floor (L g : Nat) {b : Nat} (hb : 0 < b) (i : Nat) : g * i ≤ finish L g b i := by
  have c := chain_drain (finish_feasible L g b hb) 0 i
  rw [Nat.zero_add] at c
  omega

/-- Little's law with `b` slots: `b j` further copies cost at least `j` hold times, so the rate is at most `b / L`. -/
theorem little (L g : Nat) {b : Nat} (hb : 0 < b) (j : Nat) : L * j ≤ finish L g b (b * j) :=
  chain_hold (finish_feasible L g b hb) j

/-- Plateau: once `L ≤ b g`, the finish times are `g i`, independent of `b`. -/
theorem plateau {L g b : Nat} (h : L ≤ b * g) (i : Nat) : finish L g b i = g * i := by
  by_cases hc : b * g ≤ L
  · rw [finish_low hc]
    have e : L = g * b := by rw [Nat.mul_comm g b]; omega
    have hi : b * (i / b) + i % b = i := Nat.div_add_mod i b
    calc L * (i / b) + g * (i % b) = g * (b * (i / b)) + g * (i % b) := by rw [e, Nat.mul_assoc]
      _ = g * (b * (i / b) + i % b) := (Nat.mul_add g _ _).symm
      _ = g * i := by rw [hi]
  · exact finish_high hc i

/-- Below the knee copy `b` is strictly late, so the knee is exact. -/
theorem below_knee {L g b : Nat} (hb : 0 < b) (h : b * g < L) : g * b < finish L g b b := by
  rw [finish_low (Nat.le_of_lt h), Nat.div_self hb, Nat.mod_self, Nat.mul_one, Nat.mul_zero, Nat.add_zero,
    Nat.mul_comm g b]
  exact h

theorem sat_spec {L g : Nat} (hg : 0 < g) (b : Nat) : sat L g ≤ b ↔ L ≤ b * g := by
  unfold sat
  have h1 : g * ((L + g - 1) / g) + (L + g - 1) % g = L + g - 1 := Nat.div_add_mod _ g
  have h2 : (L + g - 1) % g < g := Nat.mod_lt _ hg
  constructor
  · intro h
    have m : g * ((L + g - 1) / g) ≤ g * b := Nat.mul_le_mul_left g h
    rw [Nat.mul_comm b g]
    omega
  · intro h
    apply Nat.le_of_not_lt
    intro hlt
    have m : g * (b + 1) ≤ g * ((L + g - 1) / g) := Nat.mul_le_mul_left g (Nat.succ_le_of_lt hlt)
    have e : g * (b + 1) = g * b + g := Nat.mul_succ g b
    rw [Nat.mul_comm b g] at h
    omega

/-- `sat L g` is exactly the least slot count that reaches the drain rate on every copy. -/
theorem knee {L g b : Nat} (hg : 0 < g) (hb : 0 < b) : (∀ i, finish L g b i = g * i) ↔ sat L g ≤ b := by
  constructor
  · intro h
    apply (sat_spec hg b).mpr
    apply Nat.le_of_not_lt
    intro hlt
    have s := below_knee (g := g) hb hlt
    rw [h b] at s
    exact Nat.lt_irrefl _ s
  · intro h i
    exact plateau ((sat_spec hg b).mp h) i

/-- The measured constants in tenths of a cycle: one-tile round trip 322.7, drain 64.1. The knee is 6. -/
theorem sm86_knee : sat 3227 641 = 6 := by decide

end Queue

/-! ### (b) Banks -/
namespace Banks

/-- An odd factor can be cancelled from divisibility by a power of two. -/
theorem odd_cancel (s : Nat) (hs : s % 2 = 1) (k : Nat) : ∀ d c, s * d = 2 ^ k * c → ∃ e, d = 2 ^ k * e := by
  induction k with
  | zero =>
    intro d _ _
    exact ⟨d, by rw [Nat.pow_zero, Nat.one_mul]⟩
  | succ k ih =>
    intro d c h
    have hp : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hp, Nat.mul_assoc 2 (2 ^ k) c] at h
    obtain ⟨a, ha⟩ : ∃ a, s = 2 * a + 1 := ⟨s / 2, by omega⟩
    have h1 : s * d = 2 * (a * d) + d := by rw [ha, Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
    obtain ⟨x, hx⟩ : ∃ x, d = 2 * x := ⟨d / 2, by omega⟩
    have h2 : s * d = 2 * (s * x) := by rw [hx, Nat.mul_left_comm]
    obtain ⟨e, he⟩ := ih x c (by omega)
    exact ⟨e, by rw [hp, hx, he, Nat.mul_assoc]⟩

/-- Two lanes of an odd-stride row never share a bank. `c` is the row offset. -/
theorem odd_injective {s k c i j : Nat} (hs : s % 2 = 1) (hi : i < 2 ^ k) (hj : j < 2 ^ k)
    (h : (s * i + c) % 2 ^ k = (s * j + c) % 2 ^ k) : i = j := by
  have key : ∀ i j, i ≤ j → j < 2 ^ k → (s * i + c) % 2 ^ k = (s * j + c) % 2 ^ k → i = j := by
    intro i j hij hj h
    have hM : 0 < 2 ^ k := Nat.lt_of_le_of_lt (Nat.zero_le _) hj
    obtain ⟨d, hd⟩ : ∃ d, j = i + d := ⟨j - i, by omega⟩
    have hmul : s * j = s * i + s * d := by rw [hd, Nat.mul_add]
    have a := Nat.div_add_mod (s * i + c) (2 ^ k)
    have b := Nat.div_add_mod (s * j + c) (2 ^ k)
    have hq : (s * i + c) / 2 ^ k ≤ (s * j + c) / 2 ^ k := Nat.div_le_div_right (by omega)
    obtain ⟨t, ht⟩ : ∃ t, (s * j + c) / 2 ^ k = (s * i + c) / 2 ^ k + t :=
      ⟨(s * j + c) / 2 ^ k - (s * i + c) / 2 ^ k, by omega⟩
    rw [ht, Nat.mul_add] at b
    obtain ⟨e, he⟩ := odd_cancel s hs k d t (by omega)
    by_cases he0 : e = 0
    · rw [he0, Nat.mul_zero] at he
      omega
    · obtain ⟨e', he'⟩ : ∃ e', e = e' + 1 := ⟨e - 1, by omega⟩
      have e2 : 2 ^ k * (e' + 1) = 2 ^ k * e' + 2 ^ k := Nat.mul_succ (2 ^ k) e'
      rw [he', e2] at he
      omega
  by_cases hij : i ≤ j
  · exact key i j hij hj h
  · exact (key j i (by omega) hi h.symm).symm

theorem split_parity (M x u r : Nat) (h : x = 2 * u + r) : M * x = 2 * M * u + M * r := by
  rw [h, Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm M 2]

theorem lift_step {s M y i a b : Nat} (hs : s % 2 = 1) (h : s * i + M * a = y + M * b) :
    ∃ i' a' b', s * i' + 2 * M * a' = y + 2 * M * b' := by
  by_cases hab : a % 2 = b % 2
  · refine ⟨i, a / 2, b / 2, ?_⟩
    have ea := split_parity M a (a / 2) (a % 2) (by omega)
    have eb := split_parity M b (b / 2) (a % 2) (by omega)
    omega
  · obtain ⟨c, hc⟩ : ∃ c, s = 2 * c + 1 := ⟨s / 2, by omega⟩
    refine ⟨i + M, a / 2, (b + 1) / 2 + c, ?_⟩
    have ea := split_parity M a (a / 2) (a % 2) (by omega)
    have eb := split_parity M (b + 1) ((b + 1) / 2) (a % 2) (by omega)
    have eb1 : M * (b + 1) = M * b + M := Nat.mul_succ M b
    have es : s * M = 2 * M * c + M := by rw [hc, Nat.add_mul, Nat.one_mul, Nat.mul_right_comm 2 c M]
    have e1 : s * (i + M) = s * i + s * M := Nat.mul_add s i M
    have e2 : 2 * M * ((b + 1) / 2 + c) = 2 * M * ((b + 1) / 2) + 2 * M * c := Nat.mul_add (2 * M) _ c
    rw [e1, e2]
    omega

/-- Every residue is reached by an odd stride. -/
theorem lift (s : Nat) (hs : s % 2 = 1) (k y : Nat) : ∃ i a b, s * i + 2 ^ k * a = y + 2 ^ k * b := by
  induction k with
  | zero => exact ⟨0, y, 0, by simp⟩
  | succ k ih =>
    obtain ⟨i, a, b, h⟩ := ih
    have hp : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hp]
    exact lift_step hs h

/-- Every bank is hit by some lane of the row. With `odd_injective` the row is a bijection onto the banks. -/
theorem odd_surjective {s k : Nat} (c : Nat) (hs : s % 2 = 1) (y : Nat) (hy : y < 2 ^ k) :
    ∃ i, i < 2 ^ k ∧ (s * i + c) % 2 ^ k = y := by
  have hM : 0 < 2 ^ k := Nat.lt_of_le_of_lt (Nat.zero_le _) hy
  have hc : c ≤ 2 ^ k * c := Nat.le_mul_of_pos_left c hM
  obtain ⟨i, a, b, h⟩ := lift s hs k (y + (2 ^ k * c - c))
  refine ⟨i % 2 ^ k, Nat.mod_lt _ hM, ?_⟩
  have e : s * i + c + 2 ^ k * a = y + 2 ^ k * (c + b) := by
    rw [Nat.mul_add (2 ^ k) c b]
    omega
  have l : (s * i + c + 2 ^ k * a) % 2 ^ k = (s * i + c) % 2 ^ k := Nat.add_mul_mod_self_left _ _ _
  have r : (y + 2 ^ k * (c + b)) % 2 ^ k = y % 2 ^ k := Nat.add_mul_mod_self_left _ _ _
  rw [e, r, Nat.mod_eq_of_lt hy] at l
  have t : s * i + c = s * (i % 2 ^ k) + c + 2 ^ k * (s * (i / 2 ^ k)) := by
    have d : 2 ^ k * (i / 2 ^ k) + i % 2 ^ k = i := Nat.div_add_mod i (2 ^ k)
    have m : s * (2 ^ k * (i / 2 ^ k) + i % 2 ^ k) = s * (2 ^ k * (i / 2 ^ k)) + s * (i % 2 ^ k) := Nat.mul_add s _ _
    rw [d, Nat.mul_left_comm s (2 ^ k) (i / 2 ^ k)] at m
    omega
  rw [t, Nat.add_mul_mod_self_left] at l
  exact l.symm

/-- Necessity: an even stride sends lanes `0` and `2^k` of a `2^(k+1)`-lane warp to one bank. -/
theorem even_collides {s : Nat} (hs : s % 2 = 0) (k c : Nat) :
    (s * 0 + c) % 2 ^ (k + 1) = (s * 2 ^ k + c) % 2 ^ (k + 1) := by
  obtain ⟨a, ha⟩ : ∃ a, s = 2 * a := ⟨s / 2, by omega⟩
  have e : s * 2 ^ k = 2 ^ (k + 1) * a := by
    rw [ha, Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, Nat.mul_right_comm 2 a (2 ^ k)]
  rw [e, Nat.mul_zero, Nat.zero_add, Nat.add_comm (2 ^ (k + 1) * a) c, Nat.add_mul_mod_self_left]

theorem odd_of_gcd {s k : Nat} (h : Nat.gcd s (2 ^ (k + 1)) = 1) : s % 2 = 1 := by
  apply Classical.byContradiction
  intro hn
  have a : 2 ∣ s := ⟨s / 2, by omega⟩
  have b : 2 ∣ 2 ^ (k + 1) := ⟨2 ^ k, by rw [Nat.pow_succ, Nat.mul_comm]⟩
  have d : 2 ∣ Nat.gcd s (2 ^ (k + 1)) := Nat.dvd_gcd a b
  rw [h] at d
  have := Nat.le_of_dvd (by decide) d
  omega

/-- Main statement: a stride coprime to the bank count makes every full-warp row a bijection onto the banks. -/
theorem coprime_bijection {s k : Nat} (h : Nat.gcd s (2 ^ (k + 1)) = 1) (c : Nat) :
    (∀ i j, i < 2 ^ (k + 1) → j < 2 ^ (k + 1) →
      (s * i + c) % 2 ^ (k + 1) = (s * j + c) % 2 ^ (k + 1) → i = j) ∧
    (∀ y, y < 2 ^ (k + 1) → ∃ i, i < 2 ^ (k + 1) ∧ (s * i + c) % 2 ^ (k + 1) = y) :=
  ⟨fun _ _ hi hj e => odd_injective (odd_of_gcd h) hi hj e, fun y hy => odd_surjective c (odd_of_gcd h) y hy⟩

end Banks

/-! ### (c) Emitted schedules -/
namespace Sched

inductive Op where
  | read
  | wait (k : Nat)
  | sink

/-- `r` reads issued, `w` tiles consumed, `d` copies guaranteed finished. Tile `i` lives in slot `i % b`. -/
structure St where
  r : Nat
  w : Nat
  d : Nat

/-- Legal execution with `b` slots and 8 group credits. A copy counts as finished only when a wait proves it. -/
inductive Run (b : Nat) : St → List Op → St → Prop where
  | nil (s : St) : Run b s [] s
  | read {r w d : Nat} {os : List Op} {t : St} (slot : r < w + b) (credit : r < d + 8)
      (rest : Run b ⟨r + 1, w, d⟩ os t) : Run b ⟨r, w, d⟩ (Op.read :: os) t
  | wait {r w d k d' : Nat} {os : List Op} {t : St} (imm : k ≤ 7) (mono : d ≤ d') (issued : d' ≤ r)
      (covers : r ≤ d' + k) (tight : d' = d ∨ d' + k = r)
      (rest : Run b ⟨r, w, d'⟩ os t) : Run b ⟨r, w, d⟩ (Op.wait k :: os) t
  | sink {r w d : Nat} {os : List Op} {t : St} (landed : w < d)
      (rest : Run b ⟨r, w + 1, d⟩ os t) : Run b ⟨r, w, d⟩ (Op.sink :: os) t

theorem Run.append {b : Nat} {s t : St} {xs : List Op} (h : Run b s xs t) :
    ∀ {ys : List Op} {u : St}, Run b t ys u → Run b s (xs ++ ys) u := by
  induction h with
  | nil s =>
    intro ys u k
    exact k
  | read a c _ ih =>
    intro ys u k
    exact Run.read a c (ih k)
  | wait a c d e f _ ih =>
    intro ys u k
    exact Run.wait a c d e f (ih k)
  | sink a _ ih =>
    intro ys u k
    exact Run.sink a (ih k)

/-- Consumed ≤ finished ≤ issued, live slots ≤ `b`, outstanding groups ≤ 8. -/
def Inv (b : Nat) (s : St) : Prop := s.w ≤ s.d ∧ s.d ≤ s.r ∧ s.r ≤ s.w + b ∧ s.r ≤ s.d + 8

/-- Safety: every state a legal execution reaches satisfies all four bounds. -/
theorem Run.safe {b : Nat} {s t : St} {os : List Op} (h : Run b s os t) : Inv b s → Inv b t := by
  induction h with
  | nil s => exact id
  | read a c _ ih =>
    intro i
    apply ih
    simp only [Inv] at i ⊢
    omega
  | wait a c d e f _ ih =>
    intro i
    apply ih
    simp only [Inv] at i ⊢
    omega
  | sink a _ ih =>
    intro i
    apply ih
    simp only [Inv] at i ⊢
    omega

/-- Two live tiles never share a slot. -/
theorem slots_distinct {b i j : Nat} (h1 : i < j) (h2 : j < i + b) : i % b ≠ j % b := by
  intro h
  have a := Nat.div_add_mod i b
  have c := Nat.div_add_mod j b
  by_cases hq : j / b ≤ i / b
  · have m : b * (j / b) ≤ b * (i / b) := Nat.mul_le_mul_left b hq
    omega
  · have m : b * (i / b + 1) ≤ b * (j / b) := Nat.mul_le_mul_left b (by omega)
    have e : b * (i / b + 1) = b * (i / b) + b := Nat.mul_succ b (i / b)
    omega

/-- `r - w - 1` is the loosest wait that still covers tile `w`. -/
theorem loosest {r w k : Nat} (h : w < r) : w + 1 ≤ r - k ↔ k ≤ r - w - 1 := by omega

def fill : Nat → List Op
  | 0 => []
  | m + 1 => Op.read :: fill m

def steady (D : Nat) : Nat → List Op
  | 0 => []
  | m + 1 => Op.wait (D - 1) :: Op.sink :: Op.read :: steady D m

def drain : Nat → List Op
  | 0 => []
  | k + 1 => Op.wait k :: Op.sink :: drain k

/-- What `bronze::lag` emits for `D + m` tiles. The list depends on `D` and `m` only: every wait depth is a literal. -/
def emit (D m : Nat) : List Op := fill D ++ (steady D m ++ drain D)

theorem run_fill {b : Nat} (m : Nat) : ∀ r, r + m ≤ b → r + m ≤ 8 → Run b ⟨r, 0, 0⟩ (fill m) ⟨r + m, 0, 0⟩ := by
  induction m with
  | zero => intro r _ _; exact Run.nil _
  | succ m ih =>
    intro r h1 h2
    have e : r + (m + 1) = r + 1 + m := by omega
    rw [e]
    exact Run.read (by omega) (by omega) (ih (r + 1) (by omega) (by omega))

theorem run_steady {b D : Nat} (h0 : 0 < D) (hb : D ≤ b) (h8 : D ≤ 8) (m : Nat) :
    ∀ w, Run b ⟨w + D, w, w⟩ (steady D m) ⟨w + m + D, w + m, w + m⟩ := by
  induction m with
  | zero => intro w; exact Run.nil _
  | succ m ih =>
    intro w
    have e : w + (m + 1) = w + 1 + m := by omega
    rw [e]
    have next := ih (w + 1)
    have e2 : w + 1 + D = w + D + 1 := by omega
    rw [e2] at next
    exact Run.wait (d' := w + 1) (by omega) (by omega) (by omega) (by omega) (Or.inr (by omega))
      (Run.sink (by omega) (Run.read (by omega) (by omega) next))

theorem run_drain {b : Nat} (k : Nat) : ∀ w, k ≤ 8 → Run b ⟨w + k, w, w⟩ (drain k) ⟨w + k, w + k, w + k⟩ := by
  induction k with
  | zero => intro w _; exact Run.nil _
  | succ k ih =>
    intro w h
    have next := ih (w + 1) (by omega)
    have e : w + 1 + k = w + (k + 1) := by omega
    rw [e] at next
    exact Run.wait (d' := w + 1) (by omega) (by omega) (by omega) (by omega) (Or.inr (by omega))
      (Run.sink (by omega) next)

/-- Liveness: for any depth `1 ≤ D ≤ min b 8` the emitted sequence runs to the end and retires all `D + m` tiles. -/
theorem emit_live {b D : Nat} (h0 : 0 < D) (hb : D ≤ b) (h8 : D ≤ 8) (m : Nat) :
    Run b ⟨0, 0, 0⟩ (emit D m) ⟨D + m, D + m, D + m⟩ := by
  have a := run_fill (b := b) D 0 (by omega) (by omega)
  have s := run_steady (b := b) h0 hb h8 m 0
  have d := run_drain (b := b) D m h8
  have e1 : 0 + m = m := Nat.zero_add m
  have e2 : m + D = D + m := Nat.add_comm m D
  rw [e1] at s
  rw [e2] at s d
  exact a.append (s.append d)

/-- Safety and slot bound for every prefix: whatever state a prefix reaches, at most `D` slots are live. -/
theorem prefix_safe {D : Nat} {t : St} {os : List Op} (h : Run D ⟨0, 0, 0⟩ os t) :
    t.w ≤ t.d ∧ t.d ≤ t.r ∧ t.r ≤ t.w + D ∧ t.r ≤ t.d + 8 := by
  have i : Inv D ⟨0, 0, 0⟩ := by
    show (0 : Nat) ≤ 0 ∧ (0 : Nat) ≤ 0 ∧ (0 : Nat) ≤ 0 + D ∧ (0 : Nat) ≤ 0 + 8
    exact ⟨Nat.le_refl 0, Nat.le_refl 0, Nat.zero_le _, Nat.zero_le _⟩
  exact h.safe i

end Sched
/-! ### (d) Theorem 3: the knee in bytes -/
namespace Knee
open Queue

/-- Timeline in cycles. One tile is `S` bytes, the return path moves `R` bytes per cycle, a slot is held `L` cycles. -/
structure ByteFeasible (L R S b : Nat) (f : Nat → Nat) : Prop where
  drain : ∀ i, R * f i + S ≤ R * f (i + 1)
  hold : ∀ i, f i + L ≤ f (i + b)

/-- Counting time in bytes of drain capacity turns the byte law into the tile law with hold `L R` and drain `S`. -/
theorem ByteFeasible.scaled {L R S b : Nat} {f : Nat → Nat} (h : ByteFeasible L R S b f) :
    Feasible (L * R) S b (fun i => R * f i) := by
  refine ⟨h.drain, fun i => ?_⟩
  have m := Nat.mul_le_mul_left R (h.hold i)
  rw [Nat.mul_add, Nat.mul_comm R L] at m
  exact m

/-- Saturation depth `⌈L R / S⌉`: the bandwidth-delay product counted in tiles. -/
def depth (L R S : Nat) : Nat := sat (L * R) S

/-- Every real timeline obeys the closed form, so `depth` limits hardware time and not only the idealized recurrence. -/
theorem byte_lower_bound {L R S b : Nat} {f : Nat → Nat} (h : ByteFeasible L R S b f) (i : Nat) :
    finish (L * R) S b i ≤ R * f i := finish_le h.scaled i

/-- The byte law is satisfiable with equality: at `R = 1` the closed form itself obeys it. -/
theorem byte_attained (L S b : Nat) (hb : 0 < b) : ByteFeasible L 1 S b (finish L S b) := by
  have h := finish_feasible L S b hb
  exact ⟨fun i => by rw [Nat.one_mul, Nat.one_mul]; exact h.drain i, h.hold⟩

theorem depth_spec {L R S : Nat} (hS : 0 < S) (b : Nat) : depth L R S ≤ b ↔ L * R ≤ b * S := sat_spec hS b

/-- Theorem 3. `b` slots reach the drain rate on every tile iff `b ≥ ⌈L R / S⌉`. -/
theorem multi_tile_knee {L R S b : Nat} (hS : 0 < S) (hb : 0 < b) :
    (∀ i, finish (L * R) S b i = S * i) ↔ depth L R S ≤ b := knee hS hb

theorem depth_eq_iff {L R S B : Nat} (hS : 0 < S) (hB : 0 < B) :
    depth L R S = B ↔ (B - 1) * S < L * R ∧ L * R ≤ B * S := by
  have a := depth_spec (L := L) (R := R) hS B
  have c := depth_spec (L := L) (R := R) hS (B - 1)
  constructor
  · intro h
    exact ⟨Nat.lt_of_not_le fun q => by have := c.mpr q; omega, a.mp (by omega)⟩
  · intro h
    have p := a.mpr h.2
    have q : ¬ depth L R S ≤ B - 1 := fun x => absurd (c.mp x) (Nat.not_le_of_lt h.1)
    omega

/-- Smaller tiles never need fewer slots. -/
theorem depth_antitone {L R S S' : Nat} (hS : 0 < S) (h : S ≤ S') : depth L R S' ≤ depth L R S :=
  (depth_spec (Nat.lt_of_lt_of_le hS h) _).mpr
    (Nat.le_trans ((depth_spec hS _).mp (Nat.le_refl _)) (Nat.mul_le_mul_left _ h))

/-- Inverse scaling, exact with ceilings: tiles `k` times larger divide the knee by `k`. -/
theorem depth_scale {L R S k : Nat} (hS : 0 < S) (hk : 0 < k) : depth L R (k * S) = sat (depth L R S) k := by
  have key : ∀ b, depth L R (k * S) ≤ b ↔ sat (depth L R S) k ≤ b := by
    intro b
    rw [depth_spec (Nat.mul_pos hk hS), sat_spec hk, depth_spec hS, Nat.mul_assoc]
  exact Nat.le_antisymm ((key _).mpr (Nat.le_refl _)) ((key _).mp (Nat.le_refl _))

/-- Below the knee one more slot makes a tile strictly earlier. -/
theorem one_more_slot {L R S b : Nat} (hS : 0 < S) (hb : 0 < b) (h : b < depth L R S) :
    finish (L * R) S (b + 1) b < finish (L * R) S b b := by
  have low : b * S < L * R := Nat.lt_of_not_le fun q => absurd ((depth_spec hS b).mpr q) (Nat.not_le_of_lt h)
  have late := below_knee hb low
  have e : finish (L * R) S (b + 1) b = S * b := by
    by_cases hc : (b + 1) * S ≤ L * R
    · rw [finish_low hc, Nat.div_eq_of_lt (Nat.lt_succ_self b), Nat.mod_eq_of_lt (Nat.lt_succ_self b), Nat.mul_zero, Nat.zero_add]
    · exact finish_high hc b
  rw [e]
  exact late

/-- sm_86 constants of v2: `L = 322.7` cycles, `R = 31.93` bytes per cycle. The factor 1000 clears both decimals. -/
def sm86 (S : Nat) : Nat := depth 3227 3193 (1000 * S)

/-- The knee is 6 at 2048 bytes, 11 at 1024 and 21 at 512. A knee of 6 belongs to 2 KiB tiles, not to 1 KiB tiles. -/
theorem sm86_table : sm86 2048 = 6 ∧ sm86 1024 = 11 ∧ sm86 512 = 21 := by decide

/-- With at most 8 outstanding groups the usable depth is 6, 8, 8: small tiles run out of credits before they saturate. -/
theorem sm86_usable : min 8 (sm86 2048) = 6 ∧ min 8 (sm86 1024) = 8 ∧ min 8 (sm86 512) = 8 := by decide

/-- 512-byte and 1024-byte tiles gain from every added slot up to depth 8. -/
theorem small_tiles_improve_to_eight {S b : Nat} (hS : S = 512 ∨ S = 1024) (hb : 0 < b) (h8 : b < 8) :
    finish (3227 * 3193) (1000 * S) (b + 1) b < finish (3227 * 3193) (1000 * S) b b := by
  have t := sm86_table
  unfold sm86 at t
  rcases hS with rfl | rfl
  · exact one_more_slot (by decide) hb (by omega)
  · exact one_more_slot (by decide) hb (by omega)

/-- 2 KiB tiles gain nothing beyond depth 6. -/
theorem large_tiles_flat_from_six {b : Nat} (hb : 6 ≤ b) (i : Nat) :
    finish (3227 * 3193) (1000 * 2048) b i = 1000 * 2048 * i :=
  (multi_tile_knee (by decide) (by omega)).mpr (Nat.le_trans (Nat.le_of_eq sm86_table.1) hb) i

end Knee

/-! ### (e) Theorem 4: 32-bank row swizzle -/
namespace Swizzle

/-- XOR with a fixed row is injective, at any tile width. -/
theorem xor_cancel {a b r : Nat} (h : a ^^^ r = b ^^^ r) : a = b := by
  have e : a ^^^ r ^^^ r = b ^^^ r ^^^ r := by rw [h]
  rwa [Nat.xor_assoc, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, Nat.xor_zero] at e

/-- General form for `2^k` banks: a row and a column of a `2^k × 2^k` tile are both conflict-free, and banks stay in range. -/
theorem tile_conflict_free {k r c i j : Nat} :
    (i ^^^ r = j ^^^ r → i = j) ∧ (c ^^^ i = c ^^^ j → i = j) ∧ (c < 2 ^ k → r < 2 ^ k → c ^^^ r < 2 ^ k) :=
  ⟨xor_cancel, fun h => xor_cancel (r := c) (by rw [Nat.xor_comm i c, Nat.xor_comm j c]; exact h),
    fun hc hr => Nat.xor_lt_two_pow hc hr⟩

def bank (row col : Fin 32) : Fin 32 := col ^^^ row

theorem bank_involutive : ∀ row col : Fin 32, bank row (bank row col) = col := by decide +kernel

/-- An element and its transpose partner lie in the same bank. -/
theorem bank_symm : ∀ row col : Fin 32, bank row col = bank col row := by decide +kernel

theorem row_conflict_free (row : Fin 32) {i j : Fin 32} (h : bank row i = bank row j) : i = j := by
  have e : bank row (bank row i) = bank row (bank row j) := by rw [h]
  rwa [bank_involutive, bank_involutive] at e

theorem col_conflict_free (col : Fin 32) {i j : Fin 32} (h : bank i col = bank j col) : i = j := by
  rw [bank_symm i col, bank_symm j col] at h
  exact row_conflict_free col h

/-- Storage map of the tile: `(row, col) ↦ (row, col ^^^ row)`. The second component is the bank. -/
def store (p : Fin 32 × Fin 32) : Fin 32 × Fin 32 := (p.1, bank p.1 p.2)

/-- Theorem 4, transpose. Row warps and column warps each hit 32 distinct banks, no two elements share a cell,
and `(row, col)` and `(col, row)` share a bank. -/
theorem transpose_conflict_free :
    (∀ row i j, (store (row, i)).2 = (store (row, j)).2 → i = j) ∧
    (∀ col i j, (store (i, col)).2 = (store (j, col)).2 → i = j) ∧
    (∀ p q, store p = store q → p = q) ∧
    (∀ row col, (store (row, col)).2 = (store (col, row)).2) := by
  refine ⟨fun row _ _ h => row_conflict_free row h, fun col _ _ h => col_conflict_free col h, ?_, bank_symm⟩
  rintro ⟨r, c⟩ ⟨r', c'⟩ h
  have h1 : r = r' := congrArg Prod.fst h
  have h2 : bank r c = bank r' c' := congrArg Prod.snd h
  subst h1
  rw [row_conflict_free r h2]

/-- Without the swizzle every lane of a column warp hits the bank `col`. -/
theorem plain_column_serializes (col i j : Fin 32) : (i, col).2 = (j, col).2 := rfl

/-- Lane `i` of a warp with word stride `s` touches word `s i`: row `s i / 32`, column `s i % 32`, 32 banks. -/
def swizzled (s : Nat) (i : Fin 32) : Nat := ((s * i.val) % 32 ^^^ (s * i.val) / 32) % 32
def plain (s : Nat) (i : Fin 32) : Nat := (s * i.val) % 32

/-- Lanes on bank `b`, and the largest such count: the number of passes the access needs. -/
def lanes (f : Fin 32 → Nat) (b : Nat) : Nat := (List.finRange 32).countP fun i => f i == b
def degree (f : Fin 32 → Nat) : Nat := (List.range 32).foldl (fun m b => max m (lanes f b)) 0

/-- Theorem 4, strides. At strides 1, 2, 4, 8, 16, 32 all rows are below 32 and no two lanes share a bank. -/
theorem pow_two_stride_conflict_free :
    ∀ (k : Fin 6) (i j : Fin 32), swizzled (2 ^ k.val) i = swizzled (2 ^ k.val) j → i = j := by decide +kernel

/-- The same access without the swizzle needs `2^k` passes: 32 at stride 32. -/
theorem plain_degree : ∀ k : Fin 6, degree (plain (2 ^ k.val)) = 2 ^ k.val := by decide +kernel

/-- The bound `row < 32` is needed. Among strides `2^0 .. 2^10` the swizzle is conflict-free exactly up to 32. -/
theorem pow_two_iff : ∀ k : Fin 11, degree (swizzled (2 ^ k.val)) = 1 ↔ k.val ≤ 5 := by decide +kernel

/-- Past stride 32 it degrades: 2 passes at 64, 4 at 128, .., 32 at 1024. -/
theorem wide_degree : ∀ k : Fin 6, degree (swizzled (32 * 2 ^ k.val)) = 2 ^ k.val := by decide +kernel

/-- The swizzle also creates conflicts: strides 31 and 33 are free without it and need 31 and 32 passes with it. -/
theorem swizzle_hurts_odd : degree (plain 31) = 1 ∧ degree (plain 33) = 1 ∧
    degree (swizzled 31) = 31 ∧ degree (swizzled 33) = 32 := by decide +kernel

end Swizzle

/-! ### (f) Theorem 5: double buffering -/
namespace Buffer

/-- Tile `i` is fetched in step `i` into buffer `i % b` and drained in steps `i + lead .. i + lag`.
`landed`: the fetch step is over when the drain starts. `reuse`: the drain is over when the buffer is fetched into again. -/
structure HazardFree (n b lead lag : Nat) : Prop where
  landed : ∀ i, i < n → i < i + lead
  reuse : ∀ i j, i < j → j < n → i % b = j % b → i + lag < j

theorem hazard_iff {n b lead lag : Nat} (hb : 0 < b) (hn : b < n) :
    HazardFree n b lead lag ↔ 1 ≤ lead ∧ lag ≤ b - 1 := by
  constructor
  · intro h
    have a := h.landed 0 (by omega)
    have c := h.reuse 0 b hb hn (by rw [Nat.zero_mod, Nat.mod_self])
    omega
  · intro h
    refine ⟨fun i _ => by omega, fun i j hij _ e => ?_⟩
    have far : i + b ≤ j := Nat.le_of_not_lt fun q => Sched.slots_distinct hij q e
    omega

/-- Buffers in use in step `t`. -/
def occ (n lag t : Nat) : Nat := (List.range n).countP fun i => decide (i ≤ t ∧ t ≤ i + lag)

/-- Load vector over the whole run. -/
def load (n lag : Nat) : List Nat := (List.range (n + lag)).map (occ n lag)

theorem occ_succ (n lag t : Nat) : occ (n + 1) lag t = occ n lag t + if n ≤ t ∧ t ≤ n + lag then 1 else 0 := by
  unfold occ
  rw [List.range_succ, List.countP_append, List.countP_singleton]
  simp only [decide_eq_true_eq]

theorem occ_one (n t : Nat) :
    occ n 1 t = if t < n then (if t = 0 then 1 else 2) else if t = n ∧ 0 < n then 1 else 0 := by
  induction n with
  | zero => simp [occ]
  | succ n ih =>
    rw [occ_succ, ih]
    repeat' split
    all_goals omega

theorem load_one (m : Nat) : load (m + 1) 1 = 1 :: (List.replicate m 2 ++ [1]) := by
  apply List.ext_getElem
  · simp [load]
  · intro t h1 h2
    simp only [load, List.getElem_map, List.getElem_range, occ_one]
    cases t with
    | zero => simp
    | succ t =>
      rw [List.getElem_cons_succ, List.getElem_append]
      simp only [load, List.length_map, List.length_range] at h1
      simp only [List.length_replicate, List.getElem_replicate, List.getElem_singleton]
      repeat' split
      all_goals omega

/-- Theorem 5. With two buffers and more than two tiles, a schedule that drains no later than it frees (`lead ≤ lag`) is
hazard-free with load vector `[1, 2, .., 2, 1]` iff the fetch leads by at least one step and the drain lags by at most `b - 1`. -/
theorem double_buffer_iff {n lead lag : Nat} (hn : 2 < n) (hw : lead ≤ lag) :
    (HazardFree n 2 lead lag ∧ load n lag = 1 :: (List.replicate (n - 1) 2 ++ [1])) ↔ 1 ≤ lead ∧ lag ≤ 2 - 1 := by
  rw [hazard_iff (by decide) hn]
  constructor
  · exact fun h => h.1
  · intro h
    refine ⟨h, ?_⟩
    have e : lag = 1 := by omega
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    rw [e, load_one m, Nat.add_sub_cancel]

/-- One fetch per step, one drain per step, and a tile is drained only after its fetch step. -/
structure Ports (n : Nat) (φ ψ : Nat → Nat) : Prop where
  fetch : ∀ i, i + 1 < n → φ i < φ (i + 1)
  drain : ∀ i, i + 1 < n → ψ i < ψ (i + 1)
  landed : ∀ i, i < n → φ i < ψ i

theorem Ports.fetch_ge {n : Nat} {φ ψ : Nat → Nat} (h : Ports n φ ψ) : ∀ i, i < n → i ≤ φ i := by
  intro i
  induction i with
  | zero => exact fun _ => Nat.zero_le _
  | succ i ih =>
    intro hi
    have a := h.fetch i hi
    have c := ih (by omega)
    omega

theorem Ports.drain_tail {n : Nat} {φ ψ : Nat → Nat} (h : Ports n φ ψ) (k : Nat) :
    ∀ i, i + k < n → ψ i + k ≤ ψ (i + k) := by
  induction k with
  | zero => exact fun _ _ => Nat.le_refl _
  | succ k ih =>
    intro i hi
    have a := ih i (by omega)
    have c := h.drain (i + k) (by omega)
    have e : i + (k + 1) = i + k + 1 := by omega
    rw [e]
    omega

/-- Lower bound for any number of buffers: tile `i` is drained in step `i + 1` or later, so `n` tiles take `n + 1` steps. -/
theorem makespan_lower {n : Nat} {φ ψ : Nat → Nat} (h : Ports n φ ψ) {i : Nat} (hi : i < n) : i + 1 ≤ ψ i :=
  Nat.lt_of_le_of_lt (h.fetch_ge i hi) (h.landed i hi)

/-- Optimality and uniqueness: a schedule that finishes in `n + 1` steps is the ping-pong one, so its load vector is
`[1, 2, .., 2, 1]` and two buffers are enough. -/
theorem ping_pong_unique {n : Nat} {φ ψ : Nat → Nat} (h : Ports n φ ψ) (hm : ∀ i, i < n → ψ i ≤ n) :
    ∀ i, i < n → φ i = i ∧ ψ i = i + 1 := by
  intro i hi
  have a := h.fetch_ge i hi
  have c := h.landed i hi
  have d := h.drain_tail (n - 1 - i) i (by omega)
  have e : i + (n - 1 - i) = n - 1 := by omega
  have f := hm (n - 1) (by omega)
  rw [e] at d
  omega

/-- The bound is attained, so `Ports` is not vacuous: fetch tile `i` in step `i`, drain it in step `i + 1`. -/
theorem ping_pong_ports (n : Nat) : Ports n (fun i => i) (fun i => i + 1) ∧ ∀ i, i < n → i + 1 ≤ n :=
  ⟨⟨fun i _ => Nat.lt_succ_self i, fun i _ => Nat.lt_succ_self (i + 1), fun i _ => Nat.lt_succ_self i⟩, fun _ h => h⟩

/-- A single buffer cannot do it: `n` tiles then need `2 n` steps. -/
theorem single_buffer_lower {n : Nat} {φ ψ : Nat → Nat} (h : Ports n φ ψ) (one : ∀ i, i + 1 < n → ψ i < φ (i + 1)) :
    ∀ i, i < n → 2 * i + 1 ≤ ψ i := by
  intro i
  induction i with
  | zero =>
    intro hi
    have a := h.landed 0 hi
    omega
  | succ i ih =>
    intro hi
    have a := ih (by omega)
    have c := one i hi
    have d := h.landed (i + 1) hi
    omega

end Buffer
end BronzeDial

#print axioms BronzeDial.Queue.finish_low
#print axioms BronzeDial.Queue.finish_high
#print axioms BronzeDial.Queue.chain_drain
#print axioms BronzeDial.Queue.chain_hold
#print axioms BronzeDial.Queue.finish_le
#print axioms BronzeDial.Queue.finish_feasible
#print axioms BronzeDial.Queue.Feasible.weaken
#print axioms BronzeDial.Queue.finish_antitone
#print axioms BronzeDial.Queue.drain_floor
#print axioms BronzeDial.Queue.little
#print axioms BronzeDial.Queue.plateau
#print axioms BronzeDial.Queue.below_knee
#print axioms BronzeDial.Queue.sat_spec
#print axioms BronzeDial.Queue.knee
#print axioms BronzeDial.Queue.sm86_knee
#print axioms BronzeDial.Banks.odd_cancel
#print axioms BronzeDial.Banks.odd_injective
#print axioms BronzeDial.Banks.split_parity
#print axioms BronzeDial.Banks.lift_step
#print axioms BronzeDial.Banks.lift
#print axioms BronzeDial.Banks.odd_surjective
#print axioms BronzeDial.Banks.even_collides
#print axioms BronzeDial.Banks.odd_of_gcd
#print axioms BronzeDial.Banks.coprime_bijection
#print axioms BronzeDial.Sched.Run.append
#print axioms BronzeDial.Sched.Run.safe
#print axioms BronzeDial.Sched.slots_distinct
#print axioms BronzeDial.Sched.loosest
#print axioms BronzeDial.Sched.run_fill
#print axioms BronzeDial.Sched.run_steady
#print axioms BronzeDial.Sched.run_drain
#print axioms BronzeDial.Sched.emit_live
#print axioms BronzeDial.Sched.prefix_safe
#print axioms BronzeDial.Knee.ByteFeasible.scaled
#print axioms BronzeDial.Knee.byte_lower_bound
#print axioms BronzeDial.Knee.byte_attained
#print axioms BronzeDial.Knee.depth_spec
#print axioms BronzeDial.Knee.multi_tile_knee
#print axioms BronzeDial.Knee.depth_eq_iff
#print axioms BronzeDial.Knee.depth_antitone
#print axioms BronzeDial.Knee.depth_scale
#print axioms BronzeDial.Knee.one_more_slot
#print axioms BronzeDial.Knee.sm86_table
#print axioms BronzeDial.Knee.sm86_usable
#print axioms BronzeDial.Knee.small_tiles_improve_to_eight
#print axioms BronzeDial.Knee.large_tiles_flat_from_six
#print axioms BronzeDial.Swizzle.xor_cancel
#print axioms BronzeDial.Swizzle.tile_conflict_free
#print axioms BronzeDial.Swizzle.bank_involutive
#print axioms BronzeDial.Swizzle.bank_symm
#print axioms BronzeDial.Swizzle.row_conflict_free
#print axioms BronzeDial.Swizzle.col_conflict_free
#print axioms BronzeDial.Swizzle.transpose_conflict_free
#print axioms BronzeDial.Swizzle.plain_column_serializes
#print axioms BronzeDial.Swizzle.pow_two_stride_conflict_free
#print axioms BronzeDial.Swizzle.plain_degree
#print axioms BronzeDial.Swizzle.pow_two_iff
#print axioms BronzeDial.Swizzle.wide_degree
#print axioms BronzeDial.Swizzle.swizzle_hurts_odd
#print axioms BronzeDial.Buffer.hazard_iff
#print axioms BronzeDial.Buffer.occ_succ
#print axioms BronzeDial.Buffer.occ_one
#print axioms BronzeDial.Buffer.load_one
#print axioms BronzeDial.Buffer.double_buffer_iff
#print axioms BronzeDial.Buffer.Ports.fetch_ge
#print axioms BronzeDial.Buffer.Ports.drain_tail
#print axioms BronzeDial.Buffer.makespan_lower
#print axioms BronzeDial.Buffer.ping_pong_unique
#print axioms BronzeDial.Buffer.ping_pong_ports
#print axioms BronzeDial.Buffer.single_buffer_lower
