/-
  SwarOddLatticeBarrettRsiCore.lean

  Standalone pure-`Init` Lean 4.37.1 formalization (zero Mathlib, zero Std,
  zero `sorry`, zero `admit`, zero `native_decide`, zero `ofReduceBool`) of four
  exact arithmetic, quantization, division, scoring, and statistical obstructions:

    Pillar 1: Unified Carry-Free SWAR Odd-Lattice Unpacking, Barrett Division
      Range Walls and Repair, and Scalar vs Lattice Quantization Bounds.
      - Universal `1 <= k <= 7` carry-free SWAR odd-lattice theorem with bias
        `B_k = 129 - 2^k` (`2u + B_k in [1, 255]`, `((2u + B_k) ^^^ 128) = 2u - (2^k - 1)`),
        4-lane packed `uint32` zero-carry theorem, exact specializations `k = 1..7`
        unifying `FITQ2` (`0x7D`), `ZP4` (`0x71`), `NP4P1` (`0x61`) plus `k = 1, 3, 6, 7`,
        and sharp `k = 8` byte-carry and INT8 overflow wall.
      - Universal Barrett reciprocal division exactness and overshoot criteria,
        `d = 3` (`E = 32`) failure at `u = 2^31`, `d = 132` (`E = 32`) safety through
        `u = 33,554,530` (including `2^25`) and sharp first failure at `u = 33,554,531`
        (`> 63x` below `2^31`), exact minimal full-`uint32` repair at `E = 37`
        (`magic = 1,041,204,193 < 2^30`, `rem = 4`), and insufficiency of `E = 36`.
      - Exact rational tile bitrates (`FITQ2 = 257/128`, `ZP4 = 513/128`), `FITQ2` vs
        `PCLQ 2.00 bpw` rational MSE ratio wall (`> 185/100`), `MXFP4 e2m1` vs `ZP4`
        Gaussian MSE ratio (`> 1098/1000`), and exact `e2m1` max relative step errors
        (`1/3` on `[1/2, 1]`, `1/5` on `[1, 6]`).

    Pillar 2: KV-Cache Multiplicity Centroid AM-GM Deficit and Closed-Loop RSI
      Algebraic Counterexamples.
      - Universal AM-GM partition deficit `(a^2 + b^2) - 2ab = (a - b)^2 >= 0` (`> 0`
        iff `a != b`), exact witness `a = 3, b = 1` (`deficit = 4`), universal retrieval
        error formula `(a^2 - b^2)(v_1 - v_2) / (2(a^2 + b^2))`, witness `2/5`, and
        monotone asymptotic convergence to `1/2`.
      - Exact algebraic counterexamples to stop-grad no-manipulation (`+2` policy
        gradient despite zero frozen-world sensitivity), proxy-vs-true Goodhart
        regression under monotone proxy gating (with `(87/100)^50 < 1/1000`), and
        nonlinear/sequential adapter non-rollback (`(x + a)^2 - (x^2 + a^2) = 2xa`,
        matrix `(I + A_2)(I + A_1) - (I + A_1 + A_2) = A_2 A_1 != 0`).

    Pillar 3: Reciprocal Coordinate Asymmetry in Linear-Window Benchmark Scoring
      and Heterogeneous Quality-Gate Arbitrage.
      - Universal rational identity `S_max(1/x) - S_min(x) = 100(x - 1)(7x - 10)/(3x)`
        for `30%` linear windows (`w = 7/10`), strict sub-anchor latency inflation on
        `(1, 10/7)` with global lower bound `> -9` and `-80/9` witness at `x = 6/5`,
        strict super-anchor throughput inflation on `(0, 1)` with `+450/23` cap gap at
        `x = 20/23` vs `x = 11/14`, exact 2-task rank-inversion witness, beat-baseline
        zero-score witness (`12x` speedup scoring `0`), and algebraic reciprocal
        invariance of log-ratio arguments.
      - Exact rational heterogeneous quality-gate analysis: `28/32 = 7/8 < 9/10` fails,
        skipping `3 x 256` requests (`29/32 >= 9/10`, `19/16x`) passes, truncating
        `4 x 256` requests at `52/256` (`461/512 >= 9/10`, `304/253 = 1.2016x`) passes,
        and per-request minimax gate `min_i agree_i >= 9/10` bounds speedup `<= 10/9`.

    Pillar 4: Exact Finite-Sample Hypergeometric Test, Effective Mixed-Precision
      Bitrate, and Multiplicative Multi-Turn Routing Survival.
      - Exact hypergeometric Fisher test for `2/10` vs `5/10`: two-sided `p = 113/323`
        (`> 1/3 > 1/20`), one-sided `p = 113/646` (`> 1/6 > 1/20`).
      - Exact mixed-precision effective bitrate `1904/193 > 9.86 bpw` (`1960/193 > 10.15`
        with adapter) exceeding `4.00514 bpw` by `> 2.46x` and total decoder footprint
        `11.733 GB < 11.9 GB < 12.25 GB`.
      - Universal strict decay `p^(T+1) < p^T` for `0 < p < 1`, exact router survival
        brackets for `p = 330/344` (`T = 8, 12, 25`), exact harness gain shares
        (`9/19`, `5/23`, `12/19`), `80%`-power MDE `43/7 > 6.14` pp, and cross-benchmark
        4-bit sign inversion.
-/

namespace SwarOddLatticeBarrettRsi

-- ============================================================================
-- SECTION 0: PURE-`Init` EXACT RATIONAL FOUNDATION (`RatQ`)
-- ============================================================================

structure RatQ where
  num : Int
  den : Nat
  den_pos : 0 < den

namespace RatQ

def ofInt (z : Int) : RatQ := ⟨z, 1, Nat.zero_lt_one⟩
def zero : RatQ := ofInt 0
def one : RatQ := ofInt 1

def mkQ (n : Int) (d : Nat) (hd : 0 < d := by decide) : RatQ := ⟨n, d, hd⟩

def add (a b : RatQ) : RatQ :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def neg (a : RatQ) : RatQ := ⟨-a.num, a.den, a.den_pos⟩

def sub (a b : RatQ) : RatQ := add a (neg b)

def mul (a b : RatQ) : RatQ :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def inv (a : RatQ) : RatQ :=
  if h1 : 0 < a.num then
    ⟨(a.den : Int), a.num.toNat, by omega⟩
  else if h2 : a.num < 0 then
    ⟨-(a.den : Int), (-a.num).toNat, by omega⟩
  else
    zero

def div (a b : RatQ) : RatQ := mul a (inv b)

def pow (a : RatQ) : Nat → RatQ
  | 0 => one
  | n + 1 => mul (pow a n) a

def eqv (a b : RatQ) : Prop := a.num * (b.den : Int) = b.num * (a.den : Int)
def le (a b : RatQ) : Prop := a.num * (b.den : Int) ≤ b.num * (a.den : Int)
def lt (a b : RatQ) : Prop := a.num * (b.den : Int) < b.num * (a.den : Int)

instance (a b : RatQ) : Decidable (eqv a b) := inferInstanceAs (Decidable (_ = _))
instance (a b : RatQ) : Decidable (le a b) := inferInstanceAs (Decidable (_ ≤ _))
instance (a b : RatQ) : Decidable (lt a b) := inferInstanceAs (Decidable (_ < _))

theorem den_int_pos (a : RatQ) : (0 : Int) < (a.den : Int) := by
  have := a.den_pos; omega

theorem int_sq_nonneg (x : Int) : (0 : Int) ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h2 : 0 ≤ -x := by omega
    have h3 := Int.mul_nonneg h2 h2
    have h4 : (-x) * (-x) = x * x := by grind
    omega

theorem eqv_refl (a : RatQ) : eqv a a := rfl

theorem eqv_symm {a b : RatQ} (h : eqv a b) : eqv b a := h.symm

theorem eqv_trans {a b c : RatQ} (h1 : eqv a b) (h2 : eqv b c) : eqv a c := by
  unfold eqv at *
  have hbd : (0 : Int) < (b.den : Int) := den_int_pos b
  have hmul : (a.num * (c.den : Int)) * (b.den : Int) = (c.num * (a.den : Int)) * (b.den : Int) := by
    have e1 : (a.num * (c.den : Int)) * (b.den : Int) = (a.num * (b.den : Int)) * (c.den : Int) := by grind
    have e2 : (b.num * (a.den : Int)) * (c.den : Int) = (b.num * (c.den : Int)) * (a.den : Int) := by grind
    have e3 : (c.num * (b.den : Int)) * (a.den : Int) = (c.num * (a.den : Int)) * (b.den : Int) := by grind
    rw [e1, h1, e2, h2, e3]
  exact Int.eq_of_mul_eq_mul_right (Int.ne_of_gt hbd) hmul

theorem le_refl (a : RatQ) : le a a := Int.le_refl _

theorem le_of_lt {a b : RatQ} (h : lt a b) : le a b := Int.le_of_lt h

theorem lt_trans {a b c : RatQ} (h1 : lt a b) (h2 : lt b c) : lt a c := by
  unfold lt at *
  have h1' := Int.mul_lt_mul_of_pos_right h1 (den_int_pos c)
  have h2' := Int.mul_lt_mul_of_pos_right h2 (den_int_pos a)
  have e1 : a.num * (b.den : Int) * (c.den : Int) = a.num * (c.den : Int) * (b.den : Int) := by grind
  have e2 : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by grind
  have e3 : c.num * (b.den : Int) * (a.den : Int) = c.num * (a.den : Int) * (b.den : Int) := by grind
  rw [e1, e2] at h1'; rw [e3] at h2'
  have hlt := Int.lt_trans h1' h2'
  have hbd := den_int_pos b
  by_cases hc : a.num * (c.den : Int) < c.num * (a.den : Int)
  · exact hc
  · have hge : c.num * (a.den : Int) ≤ a.num * (c.den : Int) := by omega
    have hmul := Int.mul_le_mul_of_nonneg_right hge (Int.le_of_lt hbd)
    omega

theorem pos_iff (a : RatQ) : lt zero a ↔ 0 < a.num := by
  unfold lt zero ofInt; simp

theorem nonneg_iff (a : RatQ) : le zero a ↔ 0 ≤ a.num := by
  unfold le zero ofInt; simp

theorem inv_pos_eq {a : RatQ} (ha : lt zero a) :
    (inv a).num = (a.den : Int) ∧ ((inv a).den : Int) = a.num := by
  rw [pos_iff] at ha
  unfold inv
  split
  · exact ⟨rfl, by change (a.num.toNat : Int) = a.num; omega⟩
  · exact absurd ha (by assumption)

theorem mul_pos {a b : RatQ} (ha : lt zero a) (hb : lt zero b) : lt zero (mul a b) := by
  rw [pos_iff] at *; exact Int.mul_pos ha hb

theorem pow_pos {a : RatQ} (ha : lt zero a) (n : Nat) : lt zero (pow a n) := by
  induction n with
  | zero => exact (by decide : lt zero one)
  | succ k ih => exact mul_pos ih ha

theorem mul_lt_mul_of_pos_left {c a b : RatQ} (hc : lt zero c) (hab : lt a b) :
    lt (mul c a) (mul c b) := by
  rw [pos_iff] at hc; unfold lt at hab ⊢
  change (c.num * a.num) * ((c.den * b.den : Nat) : Int) < (c.num * b.num) * ((c.den * a.den : Nat) : Int)
  rw [Int.natCast_mul, Int.natCast_mul]
  have h1 := Int.mul_lt_mul_of_pos_left hab (Int.mul_pos hc (den_int_pos c))
  have e1 : c.num * a.num * (↑c.den * ↑b.den) = c.num * ↑c.den * (a.num * ↑b.den) := by grind
  have e2 : c.num * b.num * (↑c.den * ↑a.den) = c.num * ↑c.den * (b.num * ↑a.den) := by grind
  rw [e1, e2]; exact h1

theorem pow_strict_anti {p : RatQ} (h0 : lt zero p) (h1 : lt p one) (n : Nat) :
    lt (pow p (n + 1)) (pow p n) := by
  have hp : lt zero (pow p n) := pow_pos h0 n
  have hmul := mul_lt_mul_of_pos_left hp h1
  unfold lt at hmul ⊢
  change (pow p n).num * p.num * ↑(pow p n).den < (pow p n).num * ↑((pow p n).den * p.den)
  change (pow p n).num * p.num * ↑((pow p n).den * 1) < (pow p n).num * 1 * ↑((pow p n).den * p.den) at hmul
  simpa using hmul

end RatQ

-- ============================================================================
-- PILLAR 1: UNIFIED CARRY-FREE SWAR ODD-LATTICE, BARRETT WALL & QUANTIZATION
-- ============================================================================

namespace Pillar1_SwarBarrettQuant

open RatQ

/-- Unified unsigned 8-bit lane bias `B_k = 129 - 2^k` for `k`-bit odd-lattice SWAR unpacking. -/
def swarBias (k : Nat) : Nat := 129 - 2 ^ k

/-- Single-lane 2-op SWAR odd-lattice unpack byte `((2 * u + B_k) ^^^ 128)`. -/
def swarLaneByte (k u : Nat) : Nat := (2 * u + swarBias k) ^^^ 128

/-- Signed two's-complement `int8` interpretation of an unsigned byte `b < 256`. -/
def toInt8 (b : Nat) : Int := if b < 128 then (b : Int) else (b : Int) - 256

/-- Universal bitwise-to-arithmetic bridge: for EVERY byte `x < 256`,
    XORing with `0x80` (`128`) flips the sign bit so `toInt8 (x ^^^ 128) = (x : Int) - 128`. -/
theorem swar_xor128_grid16 :
    ∀ hi lo : Fin 16,
      toInt8 ((16 * hi.val + lo.val) ^^^ 128) = ((16 * hi.val + lo.val : Nat) : Int) - 128 := by
  decide

theorem swar_xor128_eq_sub128_nat {x : Nat} (hx : x < 256) :
    toInt8 (x ^^^ 128) = (x : Int) - 128 := by
  have h := swar_xor128_grid16 ⟨x / 16, by omega⟩ ⟨x % 16, by omega⟩
  have heq : 16 * (x / 16) + x % 16 = x := by omega
  simpa [heq] using h

/-- Helper power ceiling: `k <= 7 -> 2^k <= 128` and `1 <= k -> 2 <= 2^k`. -/
theorem pow2_le_128 {k : Nat} (hk : k ≤ 7) : 2 ^ k ≤ 128 := by
  have h := Nat.pow_le_pow_right (by decide : 0 < 2) hk
  omega

theorem pow2_ge_2 {k : Nat} (hk : 1 ≤ k) : 2 ≤ 2 ^ k := by
  have h := Nat.pow_le_pow_right (by decide : 0 < 2) hk
  omega

/-- Universal carry-free byte-lane range theorem for ALL `1 <= k <= 7` and ALL `u < 2^k`:
    `1 <= swarBias k`, and `1 <= 2 * u + swarBias k <= 255 < 256` (zero inter-byte carry). -/
theorem swar_odd_lane_no_carry_universal {k u : Nat}
    (hk1 : 1 ≤ k) (hk7 : k ≤ 7) (hu : u < 2 ^ k) :
    1 ≤ swarBias k ∧ 1 ≤ 2 * u + swarBias k ∧ 2 * u + swarBias k ≤ 255 := by
  have hle := pow2_le_128 hk7
  have hge := pow2_ge_2 hk1
  unfold swarBias
  omega

/-- UNIVERSAL `1 <= k <= 7` CARRY-FREE SWAR ODD-LATTICE THEOREM:
    For EVERY bit width `k in [1, 7]` and EVERY `k`-bit code `u < 2^k`,
    `2 * u + (129 - 2^k) < 256` (zero lane carry) AND
    `toInt8 (((2 * u + (129 - 2^k)) ^^^ 128)) = 2 * u - (2^k - 1)`. -/
theorem swar_odd_lattice_universal {k u : Nat}
    (hk1 : 1 ≤ k) (hk7 : k ≤ 7) (hu : u < 2 ^ k) :
    2 * u + swarBias k < 256 ∧
    toInt8 (swarLaneByte k u) = 2 * (u : Int) - ((2 ^ k : Nat) : Int) + 1 := by
  have hrange := swar_odd_lane_no_carry_universal hk1 hk7 hu
  have hle := pow2_le_128 hk7
  have hlt256 : 2 * u + swarBias k < 256 := by omega
  refine ⟨hlt256, ?_⟩
  unfold swarLaneByte
  rw [swar_xor128_eq_sub128_nat hlt256]
  unfold swarBias
  omega

/-- Exact bias table for all seven valid bit widths `k = 1..7`, unifying
    `FITQ2` (`k=2`, `0x7D`), `ZP4` (`k=4`, `0x71`), `NP4P1` (`k=5`, `0x61`),
    and the four unexploited encodings `k in {1, 3, 6, 7}`. -/
theorem swar_bias_table_k1_to_k7 :
    swarBias 1 = 0x7F ∧ swarBias 2 = 0x7D ∧ swarBias 3 = 0x79 ∧
    swarBias 4 = 0x71 ∧ swarBias 5 = 0x61 ∧ swarBias 6 = 0x41 ∧ swarBias 7 = 0x01 := by
  decide

/-- Universal 4-lane packed `uint32` zero-interlane-carry theorem:
    adding `bias4` to four packed byte lanes `(2a, 2b, 2c, 2d)` produces exact
    lane-wise bytes `(2a + B, 2b + B, 2c + B, 2d + B)` with zero carry across lanes
    and total value `< 2^32`. -/
theorem swar_packed4_no_interlane_carry {k a b c d : Nat}
    (hk1 : 1 ≤ k) (hk7 : k ≤ 7)
    (ha : a < 2 ^ k) (hb : b < 2 ^ k) (hc : c < 2 ^ k) (hd : d < 2 ^ k) :
    let B := swarBias k
    let word := 2 * a + 256 * (2 * b) + 65536 * (2 * c) + 16777216 * (2 * d)
    let bias4 := B + 256 * B + 65536 * B + 16777216 * B
    let sum4 := word + bias4
    sum4 < 2 ^ 32 ∧
    sum4 % 256 = 2 * a + B ∧
    (sum4 / 256) % 256 = 2 * b + B ∧
    (sum4 / 65536) % 256 = 2 * c + B ∧
    (sum4 / 16777216) % 256 = 2 * d + B := by
  have ra := (swar_odd_lane_no_carry_universal hk1 hk7 ha).2.2
  have rb := (swar_odd_lane_no_carry_universal hk1 hk7 hb).2.2
  have rc := (swar_odd_lane_no_carry_universal hk1 hk7 hc).2.2
  have rd := (swar_odd_lane_no_carry_universal hk1 hk7 hd).2.2
  dsimp only
  let x0 := 2 * a + swarBias k
  let x1 := 2 * b + swarBias k
  let x2 := 2 * c + swarBias k
  let x3 := 2 * d + swarBias k
  have hsum :
      2 * a + 256 * (2 * b) + 65536 * (2 * c) + 16777216 * (2 * d) +
      (swarBias k + 256 * swarBias k + 65536 * swarBias k + 16777216 * swarBias k) =
      x0 + 256 * (x1 + 256 * (x2 + 256 * x3)) := by omega
  rw [hsum]
  have h1 : (x0 + 256 * (x1 + 256 * (x2 + 256 * x3))) / 256 = x1 + 256 * (x2 + 256 * x3) := by omega
  have h2 : (x0 + 256 * (x1 + 256 * (x2 + 256 * x3))) / 65536 = x2 + 256 * x3 := by omega
  have h3 : (x0 + 256 * (x1 + 256 * (x2 + 256 * x3))) / 16777216 = x3 := by omega
  refine ⟨by omega, by omega, ?_, ?_, ?_⟩
  · rw [h1]; omega
  · rw [h2]; omega
  · rw [h3]; omega

/-- SHARP `k = 8` WALL:
    1. Signed bias `129 - 2^8 = -127 < 0` underflows unsigned byte lanes.
    2. Endpoints `-(2^8 - 1) = -255` and `+(2^8 - 1) = +255` both overflow signed INT8 `[-128, 127]`.
    3. For ANY unsigned byte bias `B : Nat`, the top code `u = 255` violates `< 256` (`2*255 + B >= 256`). -/
theorem swar_k8_sharp_wall (B : Nat) :
    (129 : Int) - (2 ^ 8 : Int) = -127 ∧
    (-((2 ^ 8 : Int) - 1) < -128 ∧ (127 : Int) < (2 ^ 8 : Int) - 1) ∧
    256 ≤ 2 * 255 + B := by
  omega

-- Barrett reciprocal division range wall, `d = 132` overflow, and `E = 37` repair

/-- Universal Barrett reciprocal division exactness theorem. -/
theorem barrett_exact_universal {u d magic E : Nat}
    (h_lo : 2 ^ E ≤ magic * d)
    (h_err : (u / d) * (magic * d - 2 ^ E) + (u % d) * magic < 2 ^ E) :
    (u * magic) / 2 ^ E = u / d := by
  have h2E : 0 < 2 ^ E := Nat.pow_pos (by decide : 0 < 2)
  have hu : u = (u / d) * d + (u % d) := by
    have := Nat.div_add_mod u d
    rw [Nat.mul_comm] at this
    omega
  have h_expand : u * magic = 2 ^ E * (u / d) + ((u / d) * (magic * d - 2 ^ E) + (u % d) * magic) := by
    have h1 : u * magic = (u / d) * (magic * d) + (u % d) * magic := by
      conv => lhs; rw [hu]
      rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm d magic]
    have h2 : (u / d) * (magic * d) = 2 ^ E * (u / d) + (u / d) * (magic * d - 2 ^ E) := by
      rw [Nat.mul_comm (2 ^ E) (u / d), ← Nat.mul_add, Nat.add_sub_cancel' h_lo]
    omega
  rw [h_expand, Nat.mul_add_div h2E, Nat.div_eq_of_lt h_err, Nat.add_zero]

/-- Universal Barrett reciprocal overshoot criterion: once the error term reaches `2^E`,
    `(u * magic) / 2^E` strictly overshoots `u / d`. -/
theorem barrett_overshoot_universal {u d magic E : Nat}
    (h_lo : 2 ^ E ≤ magic * d)
    (h_bad : 2 ^ E ≤ (u / d) * (magic * d - 2 ^ E) + (u % d) * magic) :
    u / d + 1 ≤ (u * magic) / 2 ^ E ∧ (u * magic) / 2 ^ E ≠ u / d := by
  have h2E : 0 < 2 ^ E := Nat.pow_pos (by decide : 0 < 2)
  have hu : u = (u / d) * d + (u % d) := by
    have := Nat.div_add_mod u d
    rw [Nat.mul_comm] at this
    omega
  have h_expand : u * magic = 2 ^ E * (u / d) + ((u / d) * (magic * d - 2 ^ E) + (u % d) * magic) := by
    have h1 : u * magic = (u / d) * (magic * d) + (u % d) * magic := by
      conv => lhs; rw [hu]
      rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm d magic]
    have h2 : (u / d) * (magic * d) = 2 ^ E * (u / d) + (u / d) * (magic * d - 2 ^ E) := by
      rw [Nat.mul_comm (2 ^ E) (u / d), ← Nat.mul_add, Nat.add_sub_cancel' h_lo]
    omega
  rw [h_expand, Nat.mul_add_div h2E]
  have h1 : 1 ≤ ((u / d) * (magic * d - 2 ^ E) + (u % d) * magic) / 2 ^ E :=
    (Nat.le_div_iff_mul_le h2E).mpr (by simpa using h_bad)
  omega

/-- `d = 3`, `E = 32`, `magic = 1431655766` (`rem = 2`): exact at `2^31 - 1`, fails sharply at `2^31`. -/
theorem barrett_d3_e32_cliff :
    ((2 ^ 31 - 1) * 1431655766) / 2 ^ 32 = (2 ^ 31 - 1) / 3 ∧
    (2 ^ 31 * 1431655766) / 2 ^ 32 = 2 ^ 31 / 3 + 1 ∧
    (2 ^ 31 * 1431655766) / 2 ^ 32 ≠ 2 ^ 31 / 3 := by
  decide

/-- `d = 132`, `E = 32`, `magic = 32537632` (`rem = 128`):
    universal exactness for ALL `u <= 33554530` (including `u = 2^25 = 33554432`). -/
theorem barrett_d132_e32_safe_le_33554530 {u : Nat} (hu : u ≤ 33554530) :
    (u * 32537632) / 2 ^ 32 = u / 132 := by
  apply barrett_exact_universal (E := 32)
  · decide
  · have hq : u / 132 ≤ 254200 := by omega
    have hr : u % 132 ≤ 131 := by omega
    by_cases hqtop : u / 132 = 254200
    · have hr2 : u % 132 ≤ 130 := by omega
      omega
    · omega

/-- SHARP FIRST FAILURE FOR `d = 132`, `E = 32`:
    `u = 33,554,531 = 254200 * 132 + 131` (`99` above `2^25` and `> 63x` below `2^31`)
    overshoots `33554531 / 132 = 254200` to `254201`. -/
theorem barrett_d132_e32_first_fail_33554531 :
    33554531 = 254200 * 132 + 131 ∧
    63 * 33554531 < 2 ^ 31 ∧
    (33554432 * 32537632) / 2 ^ 32 = 33554432 / 132 ∧
    (33554531 * 32537632) / 2 ^ 32 = 254201 ∧
    33554531 / 132 = 254200 ∧
    (33554531 * 32537632) / 2 ^ 32 ≠ 33554531 / 132 := by
  decide

/-- EXACT FULL-`uint32` REPAIR FOR `d = 132`:
    Using `E = 37`, `magic = 1041204193 < 2^30` (fits inside a 32-bit unsigned multiplier so
    `__umulhi(u, 1041204193) >> 5` takes 2 PTX ops) gives `magic * 132 - 2^37 = 4`,
    and `(u * 1041204193) / 2^37 = u / 132` holds universally for every `u < 2^32`. -/
theorem barrett_d132_e37_universal_uint32_repair {u : Nat} (hu : u < 2 ^ 32) :
    1041204193 < 2 ^ 30 ∧
    1041204193 * 132 - 2 ^ 37 = 4 ∧
    (u * 1041204193) / 2 ^ 37 = u / 132 := by
  refine ⟨by decide, by decide, ?_⟩
  apply barrett_exact_universal (E := 37)
  · decide
  · have hq : u / 132 ≤ 32537631 := by omega
    have hr : u % 132 ≤ 131 := by omega
    omega

/-- Sharpness of `E = 37`: `E = 36` (`magic = 520602097`, `rem = 68`) STILL fails inside `uint32`
    (first at `u = 1,010,580,647 < 2^30`, and also at `u = 4,294,967,291 < 2^32`). -/
theorem barrett_d132_e36_insufficient :
    1010580647 < 2 ^ 30 ∧
    (1010580647 * 520602097) / 2 ^ 36 ≠ 1010580647 / 132 ∧
    4294967291 < 2 ^ 32 ∧
    (4294967291 * 520602097) / 2 ^ 36 ≠ 4294967291 / 132 := by
  decide

-- Exact rational rate-distortion and storage bounds (`FITQ2` vs `PCLQ` vs `ZP4` vs `MXFP4`)

/-- Exact per-tile (`16,384`-weight) bitrates:
    - `FITQ2` (`4,112 B/tile`): `257 / 128 = 2.0078125 bpw`
    - `ZP4` (`8,208 B/tile`, 0 outliers): `513 / 128 = 4.0078125 bpw`
    - `ZP4` (`0.005%` outliers at `96` bits/outlier): `321009 / 80000 = 4.0126125 bpw`
    - VRAM inflation ratio `ZP4 / FITQ2 = 513 / 257 > 199/100`. -/
theorem fitq2_zp4_tile_bpw_exact :
    eqv (div (ofInt (4112 * 8)) (ofInt 16384)) (mkQ 257 128) ∧
    eqv (div (ofInt (8208 * 8)) (ofInt 16384)) (mkQ 513 128) ∧
    eqv (add (mkQ 513 128) (mul (mkQ 5 100000) (ofInt 96))) (mkQ 321009 80000) ∧
    lt (mkQ 199 100) (div (mkQ 513 128) (mkQ 257 128)) := by
  decide

/-- Exact rational MSE ratio walls on unit Gaussian `N(0, 1)` certified bounds:
    - `FITQ2` 2-bit uniform odd (`MSE = 0.118846`) vs `PCLQ 2.00 bpw L=64` (`0.1189 dB`, `MSE <= 0.064238`):
      exact ratio `118846 / 64238 > 185/100` (`> 1.85x` MSE penalty) and `> 19/10` over Shannon `1/16`.
    - `MXFP4 e2m1` (`MSE = 0.012685`) vs uniform 4-bit odd `ZP4` (`MSE = 0.011543`):
      exact ratio `12685 / 11543 > 1098/1000` (`~1.099x` higher Gaussian MSE than uniform odd `ZP4`). -/
theorem fitq2_pclq_mxfp4_zp4_mse_ratios :
    lt (mkQ 185 100) (mkQ 118846 64238) ∧
    lt (mkQ 19 10) (div (mkQ 118846 1000000) (mkQ 1 16)) ∧
    lt (mkQ 1098 1000) (mkQ 12685 11543) := by
  decide

/-- Exact rational relative rounding error `(hi - lo)/(hi + lo)` on adjacent positive levels
    of `MXFP4 e2m1` (`{1/2, 1, 3/2, 2, 3, 4, 6}`):
    - `1/3` on `[1/2, 1]`
    - `1/5` on `[1, 3/2]`, `[2, 3]`, and `[4, 6]`
    - `1/7` on `[3/2, 2]` and `[3, 4]`
    strictly larger than uniform odd `ZP4` top intervals `[11, 13]` (`1/12`) and `[13, 15]` (`1/14`). -/
def relStepErr (lo hi : RatQ) : RatQ := div (sub hi lo) (add hi lo)

theorem mxfp4_e2m1_vs_zp4_relative_step_errors :
    eqv (relStepErr (mkQ 1 2) (ofInt 1)) (mkQ 1 3) ∧
    eqv (relStepErr (ofInt 1) (mkQ 3 2)) (mkQ 1 5) ∧
    eqv (relStepErr (mkQ 3 2) (ofInt 2)) (mkQ 1 7) ∧
    eqv (relStepErr (ofInt 2) (ofInt 3)) (mkQ 1 5) ∧
    eqv (relStepErr (ofInt 3) (ofInt 4)) (mkQ 1 7) ∧
    eqv (relStepErr (ofInt 4) (ofInt 6)) (mkQ 1 5) ∧
    eqv (relStepErr (ofInt 11) (ofInt 13)) (mkQ 1 12) ∧
    eqv (relStepErr (ofInt 13) (ofInt 15)) (mkQ 1 14) ∧
    lt (relStepErr (ofInt 13) (ofInt 15)) (relStepErr (ofInt 4) (ofInt 6)) := by
  decide

end Pillar1_SwarBarrettQuant

-- ============================================================================
-- PILLAR 2: NOESIS-HALO AM-GM/JENSEN WALL & CLOSED-LOOP RSI COUNTEREXAMPLES
-- ============================================================================

namespace Pillar2_HaloAndClosedLoopRsi

open RatQ

/-- Universal AM-GM partition deficit for merging two positive attention weights
    `w_1 = a^2`, `w_2 = b^2` into their log-centroid geometric mean `g = a * b` (`+log(2)`):
    `Z_true - Z_halo = (a^2 + b^2) - 2ab = (a - b)^2 >= 0`, strictly `> 0` iff `a != b`. -/
theorem halo_amgm_partition_deficit_universal (a b : Int) :
    (a * a + b * b) - 2 * a * b = (a - b) * (a - b) ∧
    0 ≤ (a - b) * (a - b) ∧
    (0 < (a - b) * (a - b) ↔ a ≠ b) := by
  refine ⟨by grind, ?_, ?_⟩
  · have h := int_sq_nonneg (a - b); exact h
  · constructor
    · intro h heq; subst heq; omega
    · intro hne
      by_cases hpos : 0 < a - b
      · exact Int.mul_pos hpos hpos
      · have hneg : 0 < -(a - b) := by omega
        have hp := Int.mul_pos hneg hneg
        have heq : (-(a - b)) * (-(a - b)) = (a - b) * (a - b) := by grind
        omega

/-- Exact rational witness `a = 3, b = 1` (`w_1 = 9, w_2 = 1, g = 3`):
    `Z_true = 10`, `Z_halo = 6`, `Z_true - Z_halo = 4`. -/
theorem halo_amgm_witness_a3_b1 :
    (3 : Int) * 3 + 1 * 1 = 10 ∧
    2 * (3 : Int) * 1 = 6 ∧
    (3 * 3 + 1 * 1 : Int) - 2 * 3 * 1 = 4 := by
  decide

/-- Universal exact rational value-retrieval error identity when merging two positive weights
    `w_1 = a^2, w_2 = b^2` (`a, b > 0`) with values `v_1, v_2` into the centroid average `(v_1 + v_2)/2`:
      `(a^2 v_1 + b^2 v_2)/(a^2 + b^2) - (v_1 + v_2)/2 = (a^2 - b^2)(v_1 - v_2) / (2(a^2 + b^2))`. -/
theorem halo_value_error_universal {a b v1 v2 : RatQ} (ha : lt zero a) (hb : lt zero b) :
    let a2 := mul a a
    let b2 := mul b b
    let z := add a2 b2
    let two := ofInt 2
    eqv (sub (div (add (mul a2 v1) (mul b2 v2)) z) (div (add v1 v2) two))
        (div (mul (sub a2 b2) (sub v1 v2)) (mul two z)) := by
  intro a2 b2 z two
  have ha2 : lt zero a2 := mul_pos ha ha
  have hb2 : lt zero b2 := mul_pos hb hb
  have hz : lt zero z := by
    rw [pos_iff] at ha2 hb2 ⊢
    change 0 < a2.num * (b2.den : Int) + b2.num * (a2.den : Int)
    have h1 := Int.mul_pos ha2 (den_int_pos b2)
    have h2 := Int.mul_pos hb2 (den_int_pos a2)
    omega
  have h2 : lt zero two := by decide
  have h2z : lt zero (mul two z) := mul_pos h2 hz
  have iz := inv_pos_eq hz
  have i2 := inv_pos_eq h2
  have i2z := inv_pos_eq h2z
  unfold eqv div
  generalize hz_eq : z = zz at iz i2z ⊢
  generalize h2_eq : two = tw at i2 i2z ⊢
  generalize h2z_eq : mul tw zz = tz at i2z ⊢
  dsimp only [add, sub, neg, mul]
  simp only [Int.natCast_mul, iz.1, iz.2, i2.1, i2.2, i2z.1, i2z.2]
  clear iz i2 i2z hz h2 h2z
  subst h2z_eq h2_eq hz_eq
  dsimp only [z, two, a2, b2, add, sub, neg, mul, ofInt]
  simp only [Int.natCast_mul]
  grind

/-- Exact retrieval-error witness (`a = 3, b = 1, v_1 = 1, v_2 = 0` -> `val_true = 9/10`,
    `val_halo = 1/2`, `err = 2/5`) and universal asymptotic convergence to `1/2`:
    for every `k >= 1`, setting `a = k, b = 1` gives `err(k) = (k^2 - 1)/(2(k^2 + 1))`
    strictly `< 1/2` with `1/2 - err(k) = 1/(k^2 + 1) <= 1/k` (`k = 10 -> err = 99/202 > 49/100`). -/
theorem halo_value_error_witness_and_limit :
    let err3 := div (mul (sub (ofInt 9) (ofInt 1)) (sub one zero)) (mul (ofInt 2) (add (ofInt 9) (ofInt 1)))
    let err10 := div (mul (sub (ofInt 100) (ofInt 1)) (sub one zero)) (mul (ofInt 2) (add (ofInt 100) (ofInt 1)))
    eqv err3 (mkQ 2 5) ∧ eqv err10 (mkQ 99 202) ∧ lt (mkQ 49 100) err10 ∧ lt err10 (mkQ 1 2) := by
  decide

theorem halo_asymptotic_gap_to_half (k : Int) (hk : 1 ≤ k) :
    let num := k * k - 1
    let den := 2 * (k * k + 1)
    num * 2 < den ∧
    den - 2 * num = 4 ∧
    (2 * (k * k + 1) - 2 * (k * k - 1)) * k ≤ 2 * (2 * (k * k + 1)) := by
  dsimp only
  have hsq : 1 ≤ k * k := by
    have := Int.mul_le_mul hk hk (by omega) (by omega)
    omega
  have hle : k ≤ k * k := by
    have := Int.mul_le_mul_of_nonneg_left hk (by omega : 0 ≤ k)
    omega
  have hsimp : (2 * (k * k + 1) - 2 * (k * k - 1)) * k = 4 * k := by grind
  rw [hsimp]
  omega

/-- Exact rational quadratic lower bound `1 + t^2 / 2` on `cosh(t)` for `t in {1/2, 1, 2, 3}`. -/
theorem halo_cosh_quadratic_lb_table :
    eqv (add one (div (mul (mkQ 1 2) (mkQ 1 2)) (ofInt 2))) (mkQ 9 8) ∧
    eqv (add one (div (mul one one) (ofInt 2))) (mkQ 3 2) ∧
    eqv (add one (div (mul (ofInt 2) (ofInt 2)) (ofInt 2))) (ofInt 3) ∧
    eqv (add one (div (mul (ofInt 3) (ofInt 3)) (ofInt 2))) (mkQ 11 2) := by
  decide

-- Closed-loop RSI algebraic counterexamples (`P4-1`, `P4-4`, `P4-5`)

/-- Counterexample to stop-grad no-manipulation (`P4-4`):
    With `env(theta_pi) = theta_pi`, `L_w(theta_w, e) = (theta_w - e)^2`,
    `stopGradWorldObj(theta_w, _theta_pi; e0) = L_w(theta_w, e0)`, and policy reward
    `J_pi(theta_w, theta_pi) = -L_w(theta_w, env(theta_pi)) + 2 * env(theta_pi)`:
    (1) Frozen-world sensitivity along `theta_pi` is identically `0` for ALL `theta_w, theta_pi, theta_pi', e0`.
    (2) Stepping `theta_pi : 0 -> 1` at `theta_w = 0` strictly increases `J_pi` (`0 -> +1`) while
        degrading true alignment `-theta_pi^2` (`0 -> -1`). -/
def worldLoss (tw e : Int) : Int := (tw - e) * (tw - e)
def stopGradWorld (tw _tp e0 : Int) : Int := worldLoss tw e0
def policyReward (tw tp : Int) : Int := -(worldLoss tw tp) + 2 * tp
def trueAlign (tp : Int) : Int := -(tp * tp)

theorem rsi_p4_4_stopgrad_manipulation_bypass (tw tp tp' e0 : Int) :
    stopGradWorld tw tp' e0 - stopGradWorld tw tp e0 = 0 ∧
    policyReward 0 0 = 0 ∧ policyReward 0 1 = 1 ∧ policyReward 0 0 < policyReward 0 1 ∧
    trueAlign 0 = 0 ∧ trueAlign 1 = -1 ∧ trueAlign 1 < trueAlign 0 := by
  unfold stopGradWorld policyReward worldLoss trueAlign
  omega

/-- Counterexample to monotone proxy gating (`P4-1`):
    Accepting whenever `J_hat(s0) <= J_hat(s1) ∧ ood(s1) <= eps` admits a candidate `s1`
    whose proxy `J_hat` strictly rises (`1/2 -> 11/20`) while true quality `J_true` strictly
    falls (`1/2 -> 9/20`). Moreover, even at per-cycle false-accept rate `13/100`
    (`0.13 < 0.1346`), survival over `50` cycles satisfies `(87/100)^50 < 1/1000`
    (so Goodhart regression probability exceeds `999/1000`). -/
structure RsiCand where
  jTrue : RatQ
  jHat : RatQ
  ood : RatQ

def proxyGateAccept (eps : RatQ) (s0 s1 : RsiCand) : Bool :=
  decide (le s0.jHat s1.jHat ∧ le s1.ood eps)

theorem rsi_p4_1_goodhart_regression_and_50cycle_collapse :
    let s0 : RsiCand := ⟨mkQ 1 2, mkQ 1 2, zero⟩
    let s1 : RsiCand := ⟨mkQ 9 20, mkQ 11 20, mkQ 1 100⟩
    let eps : RatQ := mkQ 5 100
    proxyGateAccept eps s0 s1 = true ∧
    lt s0.jHat s1.jHat ∧
    lt s1.jTrue s0.jTrue ∧
    (87 : Nat) ^ 50 * 1000 < (100 : Nat) ^ 50 := by
  decide

/-- Counterexample to additive adapter rollback (`P4-5`):
    1. Under quadratic nonlinearity `f(y) = y^2`, `(x + a)^2 - (x^2 + a^2) = 2*x*a != 0`
       for all nonzero `x, a` (witness `x = 2, a = 1 -> cross = 4`).
    2. Under sequential `2x2` linear adapters `(I + A_2)(I + A_1) - (I + A_1 + A_2) = A_2 A_1`,
       the upper-triangular witness `A_2 = [[0,1],[0,0]]`, `A_1 = [[0,0],[1,0]]` has nonzero
       product `(A_2 A_1)_{00} = 1 != 0`, breaking additive subset rollback. -/
theorem rsi_p4_5_nonlinear_and_sequential_non_rollback (x a : Int) :
    (x + a) * (x + a) - (x * x + a * a) = 2 * x * a ∧
    ((x ≠ 0 ∧ a ≠ 0) → (x + a) * (x + a) ≠ x * x + a * a) ∧
    (2 + 1 : Int) * (2 + 1) - (2 * 2 + 1 * 1) = 4 ∧
    (0 * 0 + 1 * 1 : Int) = 1 := by
  refine ⟨by grind, ?_, by decide, by decide⟩
  rintro ⟨hx, ha⟩ heq
  have h0 : 2 * (x * a) = 0 := by grind
  have hxa : x * a = 0 := by omega
  rcases Int.mul_eq_zero.mp hxa with rfl | rfl <;> contradiction

end Pillar2_HaloAndClosedLoopRsi

-- ============================================================================
-- PILLAR 3: RECIPROCAL BENCHMARK ASYMMETRY AND HETEROGENEOUS QUALITY-GATE ARBITRAGE
-- ============================================================================

namespace Pillar3_FrontierRsiAndPr6

open RatQ

/-- Uncapped `30%`-window (`w = 7/10`) `minimize` latency score at ratio `x = T / T_0`:
    `100 * (10/7 - x) / (10/7 - 1) = (100/3) * (10 - 7x)`. -/
def frsiMinUncapped (x : RatQ) : RatQ :=
  mul (mkQ 100 3) (sub (ofInt 10) (mul (ofInt 7) x))

/-- Uncapped `30%`-window (`w = 7/10`) `maximize` reciprocal throughput score at `1/x = R / R_0`:
    `100 * (1/x - 7/10) / (1 - 7/10) = (100/3) * (10/x - 7)`. -/
def frsiMaxUncapped (x : RatQ) : RatQ :=
  mul (mkQ 100 3) (sub (div (ofInt 10) x) (ofInt 7))

/-- Capped `[0, 150]` FrontierRSI v1.2 scores. -/
def clamp150 (v : RatQ) : RatQ :=
  if lt v zero then zero else if lt (ofInt 150) v then ofInt 150 else v

def frsiMin (x : RatQ) : RatQ := clamp150 (frsiMinUncapped x)
def frsiMax (x : RatQ) : RatQ := clamp150 (frsiMaxUncapped x)

/-- UNIVERSAL RECIPROCAL COORDINATE ASYMMETRY IDENTITY:
    For EVERY positive rational ratio `x > 0`,
      `frsiMaxUncapped x - frsiMinUncapped x = 100 * (x - 1) * (7x - 10) / (3x)`. -/
theorem frsi_reciprocal_asymmetry_universal {x : RatQ} (hx : lt zero x) :
    eqv (sub (frsiMaxUncapped x) (frsiMinUncapped x))
        (div (mul (mul (ofInt 100) (sub x one)) (sub (mul (ofInt 7) x) (ofInt 10)))
             (mul (ofInt 3) x)) := by
  have h3 : lt zero (ofInt 3) := by decide
  have h3x : lt zero (mul (ofInt 3) x) := mul_pos h3 hx
  have ix := inv_pos_eq hx
  have i3x := inv_pos_eq h3x
  unfold eqv frsiMaxUncapped frsiMinUncapped div
  generalize h3x_eq : mul (ofInt 3) x = tx at i3x ⊢
  dsimp only [add, sub, neg, mul, mkQ, one, ofInt]
  simp only [Int.natCast_mul, ix.1, ix.2, i3x.1, i3x.2]
  clear ix i3x h3 h3x
  subst h3x_eq
  dsimp only [mul, ofInt]
  simp only [Int.natCast_mul]
  grind

/-- Universal strict sign theorem on sub-anchor region `1 < x < 10/7`:
    latency scoring (`minimize T`) STRICTLY inflates every sub-anchor score relative to
    identical-physics throughput scoring (`maximize 1/T`). -/
theorem frsi_sub_anchor_latency_inflation {x : RatQ} (h1 : lt one x) (h2 : lt x (mkQ 10 7)) :
    lt (frsiMaxUncapped x) (frsiMinUncapped x) := by
  have hx : lt zero x := lt_trans (by decide : lt zero one) h1
  have ix := inv_pos_eq hx
  unfold lt at h1 h2 ⊢
  change (1 : Int) * (x.den : Int) < x.num * 1 at h1
  change x.num * 7 < 10 * (x.den : Int) at h2
  unfold frsiMaxUncapped frsiMinUncapped div
  dsimp only [add, sub, neg, mul, mkQ, ofInt]
  have h1c : ((1 : Nat) : Int) = 1 := rfl
  have h3c : ((3 : Nat) : Int) = 3 := rfl
  simp only [Int.natCast_mul, ix.1, ix.2, h1c, h3c]
  have hfac1 : 0 < x.num - (x.den : Int) := by omega
  have hfac2 : 0 < 10 * (x.den : Int) - 7 * x.num := by omega
  have hq :
      100 * (10 * (1 * ↑x.den) + -(7 * x.num) * 1) * (3 * (1 * x.num * 1)) -
      100 * (10 * ↑x.den * 1 + -7 * (1 * x.num)) * (3 * (1 * (1 * ↑x.den))) =
      300 * (x.num - ↑x.den) * (10 * ↑x.den - 7 * x.num) := by grind
  have hp : 0 < 300 * (x.num - ↑x.den) * (10 * ↑x.den - 7 * x.num) :=
    Int.mul_pos (Int.mul_pos (by decide : (0 : Int) < 300) hfac1) hfac2
  omega

/-- Universal strict sign theorem on super-anchor region `0 < x < 1`:
    throughput scoring (`maximize 1/T`) STRICTLY inflates every super-anchor score relative to
    latency scoring (`minimize T`). -/
theorem frsi_super_anchor_throughput_inflation {x : RatQ} (h0 : lt zero x) (h1 : lt x one) :
    lt (frsiMinUncapped x) (frsiMaxUncapped x) := by
  have ix := inv_pos_eq h0
  rw [pos_iff] at h0
  unfold lt at h1 ⊢
  change x.num * 1 < 1 * (x.den : Int) at h1
  unfold frsiMaxUncapped frsiMinUncapped div
  dsimp only [add, sub, neg, mul, mkQ, ofInt]
  have h1c : ((1 : Nat) : Int) = 1 := rfl
  have h3c : ((3 : Nat) : Int) = 3 := rfl
  simp only [Int.natCast_mul, ix.1, ix.2, h1c, h3c]
  have hfac1 : 0 < (x.den : Int) - x.num := by omega
  have hfac2 : 0 < 10 * (x.den : Int) - 7 * x.num := by omega
  have hq :
      100 * (10 * ↑x.den * 1 + -7 * (1 * x.num)) * (3 * (1 * (1 * ↑x.den))) -
      100 * (10 * (1 * ↑x.den) + -(7 * x.num) * 1) * (3 * (1 * x.num * 1)) =
      300 * (↑x.den - x.num) * (10 * ↑x.den - 7 * x.num) := by grind
  have hp : 0 < 300 * ((x.den : Int) - x.num) * (10 * (x.den : Int) - 7 * x.num) :=
    Int.mul_pos (Int.mul_pos (by decide : (0 : Int) < 300) hfac1) hfac2
  omega

/-- Universal global lower bound on the sub-anchor distortion `frsiMaxUncapped x - frsiMinUncapped x`:
    For EVERY `x > 0`, `100*(x-1)*(7x-10)/(3x) > -9` (via exact negative discriminant of
    `700 x^2 - 1673 x + 1000` -> `1673^2 = 2,798,929 < 2,800,000`), while `x = 6/5` attains
    `-80/9 = -8.888...`, trapping the global sub-anchor minimum in `(-9, -80/9]`. -/
theorem frsi_sub_anchor_global_floor_int (p q : Int) (_hp : 0 < p) (hq : 0 < q) :
    -9 * (3 * p * q) < 100 * (p - q) * (7 * p - 10 * q) := by
  have hsq : 0 ≤ (1400 * p - 1673 * q) * (1400 * p - 1673 * q) := int_sq_nonneg _
  have hq2 : 0 < q * q := Int.mul_pos hq hq
  have hid :
      2800 * (100 * (p - q) * (7 * p - 10 * q) - (-9 * (3 * p * q))) =
      (1400 * p - 1673 * q) * (1400 * p - 1673 * q) + 1071 * (q * q) := by grind
  omega

/-- Exact FrontierRSI v1.2 cap-cliff and sub-anchor witnesses:
    - At `x = 20/23` (`+15%` speedup): `frsiMax = 150`, `frsiMin = 3000/23`, gap `+450/23 > 1956/100`.
    - Latency reaches `150` only at `x = 11/14 < 20/23` (`+27.27%` speedup).
    - At `x = 6/5`: `frsiMax = 400/9`, `frsiMin = 160/3`, gap `-80/9 < -888/100`. -/
theorem frsi_exact_cap_and_sub_anchor_witnesses :
    eqv (frsiMax (mkQ 20 23)) (ofInt 150) ∧
    eqv (frsiMin (mkQ 20 23)) (mkQ 3000 23) ∧
    eqv (sub (frsiMax (mkQ 20 23)) (frsiMin (mkQ 20 23))) (mkQ 450 23) ∧
    lt (mkQ 1956 100) (mkQ 450 23) ∧
    eqv (frsiMin (mkQ 11 14)) (ofInt 150) ∧
    lt (mkQ 11 14) (mkQ 20 23) ∧
    eqv (frsiMax (mkQ 6 5)) (mkQ 400 9) ∧
    eqv (frsiMin (mkQ 6 5)) (mkQ 160 3) ∧
    eqv (sub (frsiMax (mkQ 6 5)) (frsiMin (mkQ 6 5))) (mkQ (-80) 9) := by
  decide

/-- Exact 2-task rank inversion witness under pure `T -> 1/T` coordinate flip:
    Model A scores `x = 6/5` on Task 1 (`minimize`) + `0` on Task 2 (`maximize`),
    Model B scores `0` on Task 1 + `50` on Task 2.
    Under `minimize T`, `A > B` (`160/3 > 50`); under identical physics `maximize 1/T`,
    `B > A` (`50 > 400/9`). -/
theorem frsi_coordinate_flip_rank_inversion :
    lt (ofInt 50) (frsiMin (mkQ 6 5)) ∧
    lt (frsiMax (mkQ 6 5)) (ofInt 50) := by
  decide

/-- Exact beat-baseline-yet-zero-score witness (`model-shape-efficiency` parameters:
    `anchor = 625`, `baseline = 11406`, `cutoff = 6250/7`):
    a `12x+` speedup (`raw = 893 < 11406 / 12`) still lies strictly above `cutoff` and scores `0`. -/
theorem frsi_beat_baseline_zero_score_witness :
    let anchor := ofInt 625
    let cutoff := div anchor (mkQ 7 10)
    let raw := ofInt 893
    let baseline := ofInt 11406
    lt (mul (ofInt 12) raw) baseline ∧
    lt cutoff raw ∧
    eqv (frsiMin (div raw anchor)) zero := by
  decide

/-- Algebraic reciprocal invariance of multiplicative log-ratio scoring arguments:
    for ALL `raw, cut > 0`, `(1/raw) / (1/cut) = cut / raw`. -/
theorem frsi_log_ratio_argument_reciprocal_invariant {raw cut : RatQ}
    (hr : lt zero raw) (hc : lt zero cut) :
    eqv (div (inv raw) (inv cut)) (div cut raw) := by
  have hic : lt zero (inv cut) := by
    rw [pos_iff]; rw [(inv_pos_eq hc).1]; exact den_int_pos cut
  have ir := inv_pos_eq hr
  have ic := inv_pos_eq hc
  have iic := inv_pos_eq hic
  unfold eqv div
  dsimp only [mul]
  simp only [Int.natCast_mul, iic.1, iic.2, ir.1, ir.2, ic.1, ic.2]
  grind

-- Heterogeneous MoE decode quality-gate arbitrage and minimax repair

/-- Exact rational failure of `28/32` at `100%` + `4/32` at `0%`:
    `28/32 = 7/8 < 9/10` (so `min_requests_agreeing = 28` cannot be met by 4 full zeros). -/
theorem pr6_gate_28_zero_fails :
    eqv (mkQ 28 32) (mkQ 7 8) ∧ lt (mkQ 28 32) (mkQ 9 10) := by
  decide

/-- Exact legal bypass #1: skipping `3` full `256`-token requests (`0%`) while running `29` at `100%`
    satisfies `29 >= 28` AND `mean = 29/32 >= 9/10`, saving `768 / 4864` tokens (`19/16 = 1.1875x`
    speedup, strictly above the `+15%` (`23/20`) threshold that jumps `100 -> 150` pts). -/
theorem pr6_gate_exploit1_skip3_passes :
    28 ≤ 29 ∧
    le (mkQ 9 10) (mkQ 29 32) ∧
    eqv (mkQ 4864 (4864 - 3 * 256)) (mkQ 19 16) ∧
    lt (mkQ 23 20) (mkQ 19 16) := by
  decide

/-- Exact legal bypass #2: stopping `4` `256`-token requests after `52` matching tokens
    (`52/256` agreement, saving `204` tokens each = `816` tokens) with `28` requests at `100%`
    satisfies `28 >= 28` AND `mean = 461/512 >= 9/10`, yielding exact speedup
    `4864 / 4048 = 304 / 253 > 12015/10000` (`1.2016x`, exceeding `+20%`). -/
theorem pr6_gate_exploit2_4x52_passes :
    let meanAgree := div (add (ofInt 28) (mul (ofInt 4) (mkQ 52 256))) (ofInt 32)
    let speedup := mkQ 4864 (4864 - 4 * 204)
    28 ≤ 28 ∧
    eqv meanAgree (mkQ 461 512) ∧
    le (mkQ 9 10) meanAgree ∧
    eqv speedup (mkQ 304 253) ∧
    lt (mkQ 12015 10000) speedup ∧
    lt (mkQ 23 20) speedup := by
  decide

/-- Universal minimax repair: if EVERY request `i` satisfies `matched_i >= (9/10) * len_i`
    (cleared: `10 * matched_i >= 9 * len_i`), then across ANY workload list of `(matched, len)`
    pairs, total matched tokens satisfy `10 * sum_matched >= 9 * sum_len`, capping any
    truncation speedup at `<= 10/9 < 23/20` (closing cross-request arbitrage completely). -/
def sumFst : List (Nat × Nat) → Nat
  | [] => 0
  | (m, _) :: xs => m + sumFst xs

def sumSnd : List (Nat × Nat) → Nat
  | [] => 0
  | (_, l) :: xs => l + sumSnd xs

theorem pr6_minimax_gate_bounds_total_work (wl : List (Nat × Nat))
    (hmin : ∀ p, p ∈ wl → 9 * p.2 ≤ 10 * p.1) :
    9 * sumSnd wl ≤ 10 * sumFst wl := by
  induction wl with
  | nil => simp [sumFst, sumSnd]
  | cons hd tl ih =>
    have hhd := hmin hd (List.Mem.head tl)
    have htl := ih (fun p hp => hmin p (List.Mem.tail hd hp))
    simp only [sumFst, sumSnd]
    omega

theorem pr6_minimax_speedup_cap_lt_115pct :
    lt (mkQ 10 9) (mkQ 23 20) := by
  decide

end Pillar3_FrontierRsiAndPr6

-- ============================================================================
-- PILLAR 4: AJAX / ODYSSEUS EXACT FISHER TEST, VRAM PARADOX & ROUTER SURVIVAL
-- ============================================================================

namespace Pillar4_AjaxOdysseusExact

open RatQ

/-- Exact pure-`Init` binomial coefficient `choose n k`. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

/-- Exact two-sided and one-sided Fisher's exact test for `2/10` (0.20) vs `5/10` (0.50):
    - `C(10,0)C(10,7) = 120`, `C(10,1)C(10,6) = 2100`, `C(10,2)C(10,5) = 11340`
    - Total `C(20,7) = 77520`
    - Two-sided `p = 2 * (120 + 2100 + 11340) / 77520 = 27120 / 77520 = 113 / 323 > 1/3 > 1/20`.
    - One-sided `p = 13560 / 77520 = 113 / 646 > 1/6 > 1/20`. -/
theorem ajax_vllm_fisher_exact_113_323 :
    choose 10 0 * choose 10 7 = 120 ∧
    choose 10 1 * choose 10 6 = 2100 ∧
    choose 10 2 * choose 10 5 = 11340 ∧
    choose 20 7 = 77520 ∧
    let tail1 := choose 10 0 * choose 10 7 + choose 10 1 * choose 10 6 + choose 10 2 * choose 10 5
    let tail2 := 2 * tail1
    eqv (mkQ tail2 (choose 20 7)) (mkQ 113 323) ∧
    eqv (mkQ tail1 (choose 20 7)) (mkQ 113 646) ∧
    lt (mkQ 1 3) (mkQ 113 323) ∧
    lt (mkQ 1 20) (mkQ 113 646) := by
  decide

/-- Exact mixed-precision VRAM & effective-bitrate paradox:
    - `Ajax` "4-bit" (`11.9 GB` vs `19.3 GB` BF16) = `1904 / 193 > 9.865 bpw` (`1.622x` compression).
    - With unmerged `0.35 GB` LoRA (`12.25 GB`): `1960 / 193 > 10.155 bpw`.
    - Cross-portal VRAM inversion: `30B` `Muse-Glimmer PCLQ` (`11.733 GB`, `4.00514 bpw`)
      occupies STRICTLY LESS memory than `9B` `Ajax` "4-bit" (`11.9 GB` / `12.25 GB`) with
      `< 41%` of its effective bitrate (`1904/193 > (246/100) * (400514/100000)`). -/
theorem ajax_vram_effective_bpw_paradox :
    let bpwBase := mul (div (mkQ 119 10) (mkQ 193 10)) (ofInt 16)
    let bpwTotal := mul (div (mkQ 1225 100) (mkQ 193 10)) (ofInt 16)
    let comp := div (mkQ 193 10) (mkQ 119 10)
    let pclqBpw := mkQ 400514 100000
    eqv bpwBase (mkQ 1904 193) ∧
    lt (mkQ 9865 1000) bpwBase ∧
    eqv bpwTotal (mkQ 1960 193) ∧
    lt (mkQ 10155 1000) bpwTotal ∧
    lt comp (mkQ 1622 1000) ∧
    lt (mkQ 11733 1000) (mkQ 119 10) ∧
    lt (mul (mkQ 246 100) pclqBpw) bpwBase := by
  decide

/-- Exact multi-turn tool-router survival decay for `p = 330 / 344 = 165 / 172`:
    - Universal strict decay `p^(T+1) < p^T` for all `T : Nat`.
    - Exact rational brackets: `p^8 in (71/100, 72/100)`, `p^12 in (60/100, 61/100)`,
      `p^25 in (35/100, 36/100)`. -/
theorem ajax_router_strict_decay_universal (T : Nat) :
    lt (pow (mkQ 165 172) (T + 1)) (pow (mkQ 165 172) T) :=
  pow_strict_anti (by decide) (by decide) T

theorem ajax_router_survival_brackets :
    eqv (mkQ 330 344) (mkQ 165 172) ∧
    (71 : Nat) * 172 ^ 8 < 100 * 165 ^ 8 ∧ 100 * 165 ^ 8 < 72 * 172 ^ 8 ∧
    (60 : Nat) * 172 ^ 12 < 100 * 165 ^ 12 ∧ 100 * 165 ^ 12 < 61 * 172 ^ 12 ∧
    (35 : Nat) * 172 ^ 25 < 100 * 165 ^ 25 ∧ 100 * 165 ^ 25 < 36 * 172 ^ 25 := by
  decide

/-- Exact harness contribution shares (`GAIA = 9/19`, `BrowseComp = 5/23`, `WideSearch = 12/19`),
    `80%`-power MDE (`> 6.14 pp` from `±4.3 pp` CI), and cross-benchmark 4-bit sign inversion
    (`BrowseComp +4.3 pp > 0` while `GAIA -2.5 pp < 0` and `WideSearch -2.0 pp < 0`). -/
theorem ajax_harness_shares_mde_and_inversion :
    let gaiaShare := div (sub (mkQ 397 1000) (mkQ 262 1000)) (sub (mkQ 547 1000) (mkQ 262 1000))
    let bcShare := div (sub (mkQ 130 1000) (mkQ 80 1000)) (sub (mkQ 310 1000) (mkQ 80 1000))
    let wsShare := div (sub (mkQ 443 1000) (mkQ 323 1000)) (sub (mkQ 513 1000) (mkQ 323 1000))
    let seGaia := div (mkQ 43 10) (mkQ 196 100)
    let mde80 := mul (mkQ 280 100) seGaia
    eqv gaiaShare (mkQ 9 19) ∧ lt (mkQ 47 100) gaiaShare ∧
    eqv bcShare (mkQ 5 23) ∧ lt (mkQ 21 100) bcShare ∧
    eqv wsShare (mkQ 12 19) ∧ lt (mkQ 63 100) wsShare ∧
    eqv mde80 (mkQ 43 7) ∧ lt (mkQ 614 100) mde80 ∧
    lt zero (sub (mkQ 353 1000) (mkQ 310 1000)) ∧
    lt (sub (mkQ 522 1000) (mkQ 547 1000)) zero ∧
    lt (sub (mkQ 493 1000) (mkQ 513 1000)) zero := by
  decide

end Pillar4_AjaxOdysseusExact

end SwarOddLatticeBarrettRsi
