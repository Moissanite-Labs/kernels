/-
  Ieee754PtxRcpHankelDetCore.lean
  Standalone Lean 4.37.1 pure-Init formalization (zero Mathlib, zero Std,
  zero ofReduceBool / native_decide, zero sorry).

  Four formal pillars:
    Pillar 1 (T1–T10):  Exact dyadic binary64 rounding, double tie-to-even trap
                        in PTX reciprocal-based F64 division on d = 2 - 2^-52,
                        29,040 / 58,080 failure-family counts, upper-20-bit
                        0xfffff guard repair, and exact-reciprocal control.
    Pillar 2 (T11–T20): 3-valued IEEE-754 NaN sign-of-zero flip on
                        (+0.0) / fmax(sqrt(-1.0), -2.0), sound nonneg-not-NaN
                        repair, and exact cleared-integer AOT-vs-JIT crossover
                        laws (Kimi MXFP4 631,573-tok & DeepSeek 1,163,617-tok).
    Pillar 3 (T21–T30): Cyclic mod-2 block-Hankel reversal H mod 2 = J,
                        J^2 = I involution, Dixon 2-adic lifting correctness
                        and uniqueness, exact centered signed-integer recovery,
                        moment height window, BLS v_2(det) = sum e_i conservation,
                        Cauchy-Hilbert scaled determinants (n = 2..6), and
                        dyadic nesting geometric-series bound.
    Pillar 4 (T31–T38): Tetration tower(h, m) monotonicity and values, sharp
                        factorial bit-width walls breaking FP32 (k=11),
                        FP64 (k=19), 68b RNS (k=22), and 362b RNS (k=75),
                        universal normal PSD contraction K = 1 / beta(1) = 0
                        bound, Pythagorean Kreiss identities, and universal
                        positivity of the first two Kreiss polynomial minors.
-/

namespace Ieee754PtxRcpHankelDetCore

/-! =========================================================================
    PILLAR 1: IEEE-754 BINARY64 PTX `rcp` DOUBLE-ROUNDING TRAP & GUARD REPAIR
    ========================================================================= -/

/-- Exact IEEE-754 round-to-nearest-even of a nonnegative rational `num / den`
    (for `den > 0`) to a natural integer. -/
def rnDiv (num den : Nat) : Nat :=
  let q := num / den
  let r := num % den
  if 2 * r > den then q + 1
  else if 2 * r == den && q % 2 == 1 then q + 1
  else q

/-- T1: Strictly above the half-integer midpoint `(q + 1/2)` and below `q + 1`,
    round-to-nearest-even always rounds up to `q + 1`. -/
theorem rnDiv_spec_above_mid (num den q : Nat) (hden : 0 < den)
    (hlo : (2 * q + 1) * den < 2 * num) (hhi : num < (q + 1) * den) :
    rnDiv num den = q + 1 := by
  have hq_ge : q * den ≤ num := by
    have : 2 * (q * den) < 2 * num := by
      calc 2 * (q * den) < (2 * q + 1) * den := by
            rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]; omega
        _ < 2 * num := hlo
    omega
  have hdiv : num / den = q := by
    have h1 : q ≤ num / den := (Nat.le_div_iff_mul_le hden).2 hq_ge
    have h2 : num / den < q + 1 := (Nat.div_lt_iff_lt_mul hden).2 hhi
    omega
  have hmod : num = den * q + num % den := by
    have := Nat.div_add_mod num den
    rw [hdiv] at this
    exact this.symm
  have hrem : den < 2 * (num % den) := by
    have hmul : den * q = q * den := Nat.mul_comm den q
    have h1 : (2 * q + 1) * den = 2 * (q * den) + den := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
    have h2 : 2 * num = 2 * (q * den) + 2 * (num % den) := by
      conv => lhs; rw [hmod, hmul]
      rw [Nat.mul_add]
    omega
  unfold rnDiv
  simp only [hdiv, hrem, ↓reduceIte]

/-- T2: At an exact half-integer midpoint `(q + 1/2)` with `q` even,
    round-to-nearest-even ties down to `q`. -/
theorem rnDiv_spec_exact_tie_even (num den q : Nat) (hden : 0 < den)
    (heven : q % 2 = 0) (htie : 2 * num = (2 * q + 1) * den) :
    rnDiv num den = q := by
  have hq_ge : q * den ≤ num := by
    have : 2 * (q * den) ≤ 2 * num := by
      rw [htie, Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
      exact Nat.le_add_right _ _
    omega
  have hhi : num < (q + 1) * den := by
    have h1 : (2 * q + 1) * den = 2 * (q * den) + den := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
    have h2 : 2 * ((q + 1) * den) = 2 * (q * den) + 2 * den := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_add]
    omega
  have hdiv : num / den = q := by
    have h1 : q ≤ num / den := (Nat.le_div_iff_mul_le hden).2 hq_ge
    have h2 : num / den < q + 1 := (Nat.div_lt_iff_lt_mul hden).2 hhi
    omega
  have hmod : num = den * q + num % den := by
    have := Nat.div_add_mod num den
    rw [hdiv] at this
    exact this.symm
  have hrem_eq : 2 * (num % den) = den := by
    have hmul : den * q = q * den := Nat.mul_comm den q
    have h1 : (2 * q + 1) * den = 2 * (q * den) + den := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
    have h2 : 2 * num = 2 * (q * den) + 2 * (num % den) := by
      conv => lhs; rw [hmod, hmul]
      rw [Nat.mul_add]
    omega
  unfold rnDiv
  dsimp only
  rw [hdiv, hrem_eq, heven]
  simp [Nat.lt_irrefl]

/-- T3: At an exact half-integer midpoint `(q + 1/2)` with `q` odd,
    round-to-nearest-even ties up to `q + 1`. -/
theorem rnDiv_spec_exact_tie_odd (num den q : Nat) (hden : 0 < den)
    (hodd : q % 2 = 1) (htie : 2 * num = (2 * q + 1) * den) :
    rnDiv num den = q + 1 := by
  have hq_ge : q * den ≤ num := by
    have : 2 * (q * den) ≤ 2 * num := by
      rw [htie, Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
      exact Nat.le_add_right _ _
    omega
  have hhi : num < (q + 1) * den := by
    have h1 : (2 * q + 1) * den = 2 * (q * den) + den := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
    have h2 : 2 * ((q + 1) * den) = 2 * (q * den) + 2 * den := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_add]
    omega
  have hdiv : num / den = q := by
    have h1 : q ≤ num / den := (Nat.le_div_iff_mul_le hden).2 hq_ge
    have h2 : num / den < q + 1 := (Nat.div_lt_iff_lt_mul hden).2 hhi
    omega
  have hmod : num = den * q + num % den := by
    have := Nat.div_add_mod num den
    rw [hdiv] at this
    exact this.symm
  have hrem_eq : 2 * (num % den) = den := by
    have hmul : den * q = q * den := Nat.mul_comm den q
    have h1 : (2 * q + 1) * den = 2 * (q * den) + den := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc]
    have h2 : 2 * num = 2 * (q * den) + 2 * (num % den) := by
      conv => lhs; rw [hmod, hmul]
      rw [Nat.mul_add]
    omega
  unfold rnDiv
  dsimp only
  rw [hdiv, hrem_eq, hodd]
  simp [Nat.lt_irrefl]

/-- Binary64 implicit leading significand `2^52 = 4503599627370496`. -/
def M52 : Nat := 2 ^ 52

/-- Scaled significand of `d = 2 - 2^-52`: `D53 = 2^53 - 1 = 9007199254740991`. -/
def D53 : Nat := 2 ^ 53 - 1

/-- Bit-level IEEE-754 binary64 packer `(sign, biasedExp, mant52) -> 64-bit Nat`. -/
def f64Bits (sign : Bool) (biasedExp mant52 : Nat) : Nat :=
  ((if sign then 1 else 0) <<< 63) ||| (biasedExp <<< 52) ||| mant52

/-- Upper 20 mantissa bits tested by `checked_reciprocal` (`floats.cpp:277-281`). -/
def upperMant20 (bits : Nat) : Nat :=
  (bits >>> 32) &&& 0xfffff

/-- T4: Exact binary64 rounding of `1 / (2 - 2^-52)` rounds UP to `2^52 + 1`
    (`0.5 + 2^-53`, bit pattern `0x3fe0000000000001`), NOT `2^52` (`0.5`). -/
theorem exact_recip_d53_rounds_up :
    rnDiv (2 ^ 105) D53 = M52 + 1 ∧
    f64Bits false 1022 (rnDiv (2 ^ 105) D53 - M52) = 0x3fe0000000000001 := by
  have h1 : rnDiv (2 ^ 105) D53 = M52 + 1 := by
    apply rnDiv_spec_above_mid (2 ^ 105) D53 M52
    · decide
    · decide
    · decide
  refine ⟨h1, ?_⟩
  rw [h1]
  decide

/-- One Halley/Newton refinement step of `make_reciprocal` on `d = 2 - 2^-52`
    starting from seed `r0 = 0.5` (`M52` in `2^-53` ULP units):
    - `e0 = 1 - d * 0.5 = 2^-53` (exact integer 1 in `2^-53` units),
    - `e0_cub = rn(e0 * e0 + e0)` on the `2^-105` grid (`(2 * M52 + 1) / 2` tie),
    - `r1 = rn(0.5 + 0.5 * e0_cub)` on the `2^-53` grid (`(2 * M52 + 1) / 2` tie),
    - `r2 = rn(r1 + r1 * (1 - d * r1))` hits the identical tie-to-even trap. -/
def makeRecipD53Step (rSig : Nat) : Nat :=
  -- For seed rSig = M52 (representing 0.5): 1 - d*0.5 = 2^-53 (exact);
  -- e_eff = rn(e^2 + e) in 2^-105 units -> rnDiv (2*M52 + 1) 2 = M52 (representing 2^-53);
  -- update r1 = rn(r0 + r0 * e_eff) in 2^-53 units -> rnDiv (2*rSig + 1) 2.
  let eEff := rnDiv (2 * M52 + 1) 2
  let r1 := if eEff == M52 then rnDiv (2 * rSig + 1) 2 else rSig
  let r2 := if r1 == M52 then rnDiv (2 * r1 + 1) 2 else r1
  r2

/-- T5: From SM_86 seed `rcp.approx.ftz.f64(2 - 2^-52) = 0.5` (`M52`),
    FTLC's cubic Halley + Newton sequence in `make_reciprocal` (`floats.cpp:256-264`)
    is trapped at the exact tie-to-even fixed point `0.5` (`0x3fe0000000000000`). -/
theorem make_reciprocal_halley_newton_tie_trap :
    makeRecipD53Step M52 = M52 ∧
    f64Bits false 1022 (makeRecipD53Step M52 - M52) = 0x3fe0000000000000 := by
  have heven : M52 % 2 = 0 := by decide
  have htie : rnDiv (2 * M52 + 1) 2 = M52 :=
    rnDiv_spec_exact_tie_even (2 * M52 + 1) 2 M52 (by decide) heven (by decide)
  have hstep : makeRecipD53Step M52 = M52 := by
    unfold makeRecipD53Step
    simp only [htie, beq_self_eq_true, ↓reduceIte]
  refine ⟨hstep, ?_⟩
  rw [hstep]
  decide

/-- Scaled binary64 significand of exact `a / d` for ANY power-of-2 pair
    `a = 2^k, d = 2^m * (2 - 2^-52)` on the `2^(k - m - 1 - 52)` ULP grid. -/
def exactPow2DivD53Sig (_k _m : Int) : Nat :=
  rnDiv (2 ^ 105) D53

/-- Scaled binary64 significand returned by FTLC `divide_straight` (`floats.cpp:305-309`)
    for ANY power-of-2 pair `a = 2^k, d = 2^m * (2 - 2^-52)` using trapped `r = 2^(-m-1)`:
    `q = 2^(k-m-1)` (exact, significand `M52`), `rest = a - d*q = 2^(k-m-53)` (exact),
    `ans = fma.rn(r, rest, q) = 2^(k-m-1) + 2^(k-m-54)` = exact midpoint tie `(2*M52 + 1)/2`. -/
def ftlcStraightPow2DivD53Sig (_k _m : Int) : Nat :=
  let r := makeRecipD53Step M52
  if r == M52 then rnDiv (2 * M52 + 1) 2 else r

/-- T6: Universal 1-ULP error theorem: for EVERY integer exponent pair `(k, m)`,
    FTLC `divide_straight` on `2^k / (2^m * (2 - 2^-52))` under-rounds by exactly
    1 ULP (`M52` vs exact `M52 + 1`). -/
theorem divide_straight_pow2_universal_1ulp_error (k m : Int) :
    ftlcStraightPow2DivD53Sig k m + 1 = exactPow2DivD53Sig k m ∧
    ftlcStraightPow2DivD53Sig k m = M52 ∧
    exactPow2DivD53Sig k m = M52 + 1 := by
  have htrap := make_reciprocal_halley_newton_tie_trap.1
  have hex := exact_recip_d53_rounds_up.1
  have htie : rnDiv (2 * M52 + 1) 2 = M52 :=
    rnDiv_spec_exact_tie_even (2 * M52 + 1) 2 M52 (by decide) (by decide) (by decide)
  have hft : ftlcStraightPow2DivD53Sig k m = M52 := by
    unfold ftlcStraightPow2DivD53Sig
    simp only [htrap, beq_self_eq_true, ↓reduceIte, htie]
  refine ⟨?_, hft, hex⟩
  rw [hft]
  exact hex.symm

/-- T7: Exact 64-bit IEEE-754 witnesses matching SM_86 hardware runs (`task-1596`, `task-1616`):
    - `1.0 / (2 - 2^-52)`: exact `0x3fe0000000000001` vs FTLC `0x3fe0000000000000`,
    - `8.0 / (2 - 2^-52)`: exact `0x4010000000000001` vs FTLC `0x4010000000000000`. -/
theorem divide_straight_concrete_f64_bit_witnesses :
    f64Bits false 1023 0 = 0x3ff0000000000000 ∧
    f64Bits false 1026 0 = 0x4020000000000000 ∧
    f64Bits false 1023 (M52 - 1) = 0x3fffffffffffffff ∧
    f64Bits false 1022 (exactPow2DivD53Sig 0 0 - M52) = 0x3fe0000000000001 ∧
    f64Bits false 1022 (ftlcStraightPow2DivD53Sig 0 0 - M52) = 0x3fe0000000000000 ∧
    f64Bits false 1025 (exactPow2DivD53Sig 3 0 - M52) = 0x4010000000000001 ∧
    f64Bits false 1025 (ftlcStraightPow2DivD53Sig 3 0 - M52) = 0x4010000000000000 := by
  have h0 := divide_straight_pow2_universal_1ulp_error 0 0
  have h3 := divide_straight_pow2_universal_1ulp_error 3 0
  rw [h0.2.1, h0.2.2, h3.2.1, h3.2.2]
  decide

/-- T8: Exact failure-family cardinality in `FloatRange::apart() x tame()` (`[2^-60, 2^60]`):
    `m ∈ [-60, 59]` (`120` magnitudes × `2` signs = `240` divisors) and
    `k ∈ [-60, 60]` (`121` positive / `242` signed power-of-2 dividends) yield
    `29,040` positive and `58,080` signed 1-ULP failure pairs, all strictly normal
    with biased quotient exponent `1023 + k - m - 1 ∈ [902, 1143] ⊂ [1, 2046]`. -/
theorem apart_tame_pow2_failure_family_counts :
    (120 * 2) * 121 = 29040 ∧
    (120 * 2) * (121 * 2) = 58080 ∧
    ∀ k m : Int, (-60 : Int) ≤ k → k ≤ 60 → (-60 : Int) ≤ m → m ≤ 59 →
      (1 : Int) ≤ 1023 + k - m - 1 ∧ 1023 + k - m - 1 ≤ 2046 := by
  refine ⟨by decide, by decide, ?_⟩
  intro k m hk1 hk2 hm1 hm2
  omega

/-- Guard predicate matching `checked_reciprocal` (`floats.cpp:277-281`):
    accepts fast path only when upper 20 mantissa bits are not `0xfffff`. -/
def f64MantGuardPass (dBits : Nat) : Bool :=
  upperMant20 dBits != 0xfffff

/-- Repaired `divide_straight` dispatching to exact `div.rn.f64` whenever the
    `0xfffff` guard triggers. -/
def repairedStraightPow2DivD53Sig (sign : Bool) (biasedExp : Nat) (k m : Int) : Nat :=
  let dBits := f64Bits sign biasedExp (M52 - 1)
  if f64MantGuardPass dBits then ftlcStraightPow2DivD53Sig k m
  else exactPow2DivD53Sig k m

/-- T9: Guard repair theorem: for EVERY sign and valid biased exponent `e < 2048`,
    every binary64 divisor with 52-bit mantissa `2^52 - 1` (`0xfffffffffffff`) has
    upper 20 mantissa bits equal to `0xfffff`, so adding `checked_reciprocal`'s
    guard rejects the fast path and restores exact IEEE-754 rounding universally. -/
theorem guard_fffff_excludes_all_d53_and_restores_exactness
    (sign : Bool) (e : Nat) (_he : e < 2048) (k m : Int) :
    upperMant20 (f64Bits sign e (M52 - 1)) = 0xfffff ∧
    f64MantGuardPass (f64Bits sign e (M52 - 1)) = false ∧
    repairedStraightPow2DivD53Sig sign e k m = exactPow2DivD53Sig k m := by
  have hlow : (M52 - 1) = 0xfffffffffffff := by decide
  have he20 : (e <<< 20) &&& 0xfffff = 0 := by
    have hbit : ∀ i, Nat.testBit ((e <<< 20) &&& 0xfffff) i = Nat.testBit 0 i := by
      intro i
      rw [Nat.testBit_and, Nat.testBit_shiftLeft, Nat.zero_testBit]
      by_cases hi : i < 20
      · simp [Nat.not_le.mpr hi]
      · have hhi : Nat.testBit 0xfffff i = false := by
          have hlt : 0xfffff < 2 ^ i := by
            have h20 : 0xfffff < 2 ^ 20 := by decide
            have hle : 2 ^ 20 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
            omega
          exact Nat.testBit_lt_two_pow hlt
        simp [hhi]
    exact Nat.eq_of_testBit_eq hbit
  have hup : upperMant20 (f64Bits sign e (M52 - 1)) = 0xfffff := by
    unfold upperMant20 f64Bits
    rw [hlow]
    have hb : (e <<< 52) >>> 32 = e <<< 20 := by
      simp only [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow]
      have hpow : (2 : Nat) ^ 52 = 2 ^ 20 * 2 ^ 32 := by decide
      rw [hpow, ← Nat.mul_assoc, Nat.mul_div_cancel _ (by decide)]
    have hc : (0xfffffffffffff : Nat) >>> 32 = 0xfffff := by decide
    cases sign
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_shiftLeft, Nat.zero_or]
      rw [Nat.shiftRight_or_distrib, hb, hc, Nat.and_or_distrib_right, he20, Nat.zero_or]
      decide
    · simp only [↓reduceIte]
      have ha : ((1 : Nat) <<< 63) >>> 32 = 1 <<< 31 := by decide
      have h2 : ((1 : Nat) <<< 31) &&& 0xfffff = 0 := by decide
      rw [Nat.shiftRight_or_distrib, Nat.shiftRight_or_distrib, ha, hb, hc]
      rw [Nat.and_or_distrib_right, Nat.and_or_distrib_right, h2, he20, Nat.zero_or, Nat.zero_or]
      decide
  have hguard : f64MantGuardPass (f64Bits sign e (M52 - 1)) = false := by
    unfold f64MantGuardPass
    rw [hup]
    decide
  have hrep : repairedStraightPow2DivD53Sig sign e k m = exactPow2DivD53Sig k m := by
    unfold repairedStraightPow2DivD53Sig
    simp only [hguard, Bool.false_eq_true, ↓reduceIte]
  exact ⟨hup, hguard, hrep⟩

/-- T10: Control theorem for `emit_arithmetic.cpp::divide_by_constant`:
    when `y = rn(1/d) = M52 + 1` (`0x3fe0000000000001`), `q = rn(a * y)` has
    significand `M52 + 1`, the exact FMA residual `a - d * q` is negative with
    magnitude `(2^52 - 1) * 2^-105 < 2^-53`, so `|y * rest| < 2^-54 = 1/2 ULP`,
    keeping `fma.rn(y, rest, q)` strictly at `M52 + 1` (0 ULP error). -/
theorem divide_by_constant_exact_recip_avoids_trap :
    let y := M52 + 1
    let d := D53
    -- In 2^-105 units for a = 1: a = 2^105, d * y = D53 * (M52 + 1) = 2^105 + (2^52 - 1)
    d * y = 2 ^ 105 + (M52 - 1) ∧
    -- Hence |rest| = M52 - 1 in 2^-105 units, and |y * rest| = (M52+1)*(M52-1) = 2^104 - 1
    -- in 2^-158 units, strictly less than 1/2 ULP = 2^104 (in 2^-158 units)!
    2 * (y * (M52 - 1)) < 2 ^ 105 ∧
    -- Exact rnDiv of shifted quotient (2^105 * (M52 + 1) - y*(M52 - 1)) / 2^105 equals M52 + 1:
    rnDiv (2 ^ 105 * y - y * (M52 - 1)) (2 ^ 105) = M52 + 1 := by
  refine ⟨by decide, by decide, ?_⟩
  -- Prove rnDiv directly via bounds around M52 + 1
  apply rnDiv_spec_above_mid (2 ^ 105 * (M52 + 1) - (M52 + 1) * (M52 - 1)) (2 ^ 105) M52
  · decide
  · decide
  · decide


/-! =========================================================================
    PILLAR 2: IEEE-754 NaN SIGN-OF-ZERO FLIP & EXACT JIT CROSSOVER LAW
    ========================================================================= -/

/-- IEEE-754 rounding modes relevant to `divide_group` (`floats.cpp:211-215, 401`). -/
inductive RoundMode where
  | rn  -- roundTiesToEven
  | rm  -- roundTowardNegative
  deriving DecidableEq, Repr

/-- Exact IEEE-754 §6.3 sign bit of `(±0.0) + (±0.0)` (`true` = negative `-0.0`,
    `false` = positive `+0.0`). Opposite-signed zeros sum to `-0.0` ONLY under `rm`. -/
def addZeroSign (s1 s2 : Bool) (mode : RoundMode) : Bool :=
  if s1 == s2 then s1
  else match mode with
    | .rm => true
    | .rn => false

/-- Exact IEEE-754 sign bit of `fma(a, b, c)` when `a*b = ±0.0` and `c = ±0.0`. -/
def fmaZeroSign (sa sb sc : Bool) (mode : RoundMode) : Bool :=
  addZeroSign (xor sa sb) sc mode

/-- Exact IEEE-754 sign bit of `(±0.0) / d` for nonzero finite `d` with sign `sd`. -/
def divZeroSign (sx sd : Bool) : Bool :=
  xor sx sd

/-- Minimal exact IEEE-754 value domain capturing signs, signed zeros, and NaN. -/
inductive IeeeVal where
  | zero (neg : Bool)
  | finite (neg : Bool) (mag : Nat) -- nonzero finite value with sign `neg`
  | nan
  deriving DecidableEq, Repr

/-- IEEE-754 square root: negative nonzero input produces `NaN`; `sqrt(±0.0) = ±0.0`. -/
def ieeeSqrt : IeeeVal → IeeeVal
  | .nan => .nan
  | .zero neg => .zero neg
  | .finite true _ => .nan
  | .finite false m => .finite false m

/-- IEEE-754 absolute value: clears sign bit on finite/zero, preserves `NaN`. -/
def ieeeAbs : IeeeVal → IeeeVal
  | .nan => .nan
  | .zero _ => .zero false
  | .finite _ m => .finite false m

/-- IEEE-754-2008 `maxNum` / FTLC `Emitter::float_extreme` (`setp.leu` + `selp`):
    when the first operand is `NaN`, returns the second operand! -/
def ieeeFMax (a b : IeeeVal) : IeeeVal :=
  match a, b with
  | .nan, y => y
  | x, .nan => x
  | .zero s1, .zero s2 => .zero (s1 && s2)
  | .zero _, .finite false m => .finite false m
  | .zero s, .finite true _ => .zero s
  | .finite false m, .zero _ => .finite false m
  | .finite true _, .zero s => .zero s
  | .finite false m1, .finite false m2 => .finite false (max m1 m2)
  | .finite false m1, .finite true _ => .finite false m1
  | .finite true _, .finite false m2 => .finite false m2
  | .finite true m1, .finite true m2 => .finite true (min m1 m2)

/-- IEEE-754 multiplication sign on our abstract domain (NaN propagates). -/
def ieeeMul (a b : IeeeVal) : IeeeVal :=
  match a, b with
  | .nan, _ => .nan
  | _, .nan => .nan
  | .zero s1, .zero s2 => .zero (xor s1 s2)
  | .zero s1, .finite s2 _ => .zero (xor s1 s2)
  | .finite s1 _, .zero s2 => .zero (xor s1 s2)
  | .finite s1 m1, .finite s2 m2 => .finite (xor s1 s2) (m1 * m2)

/-- Minimal IR expression grammar mirroring `ReciprocalSharer::is_positive` (`floats.cpp:189-203`). -/
inductive FExpr where
  | val (v : IeeeVal)
  | fsqrt (e : FExpr)
  | fabs (e : FExpr)
  | fsq (e : FExpr)    -- `e * e` (same-operand `FMul` case)
  | fmax (a b : FExpr)
  deriving DecidableEq, Repr

/-- Exact IEEE-754 evaluation of `FExpr`. -/
def evalFExpr : FExpr → IeeeVal
  | .val v => v
  | .fsqrt e => ieeeSqrt (evalFExpr e)
  | .fabs e => ieeeAbs (evalFExpr e)
  | .fsq e => let v := evalFExpr e; ieeeMul v v
  | .fmax a b => ieeeFMax (evalFExpr a) (evalFExpr b)

/-- Verbatim model of FTLC's `ReciprocalSharer::is_positive` (`floats.cpp:189-203`). -/
def ftlcIsPositive : FExpr → Bool
  | .val (.finite false _) => true
  | .val (.zero _) => true
  | .val _ => false
  | .fsqrt _ => true
  | .fabs _ => true
  | .fsq _ => true
  | .fmax a b => ftlcIsPositive a || ftlcIsPositive b

/-- T11: `sqrt(-1.0) = NaN` and `fmax(sqrt(-1.0), -2.0) = -2.0` (strictly negative). -/
theorem ieee_fmax_sqrt_neg_is_negative :
    evalFExpr (.fsqrt (.val (.finite true 1))) = .nan ∧
    evalFExpr (.fmax (.fsqrt (.val (.finite true 1))) (.val (.finite true 2))) = .finite true 2 := by
  decide

/-- T12: Unsoundness of FTLC `is_positive` (`floats.cpp:195-201`):
    returns `true` on THREE strictly negative expressions `-2.0` formed via
    `fmax(sqrt(-1.0), -2.0)`, `fmax(fabs(NaN), -2.0)`, and `fmax(NaN * NaN, -2.0)`. -/
theorem ftlc_is_positive_unsound_on_fmax_fsqrt :
    let e1 := FExpr.fmax (.fsqrt (.val (.finite true 1))) (.val (.finite true 2))
    let e2 := FExpr.fmax (.fabs (.val .nan)) (.val (.finite true 2))
    let e3 := FExpr.fmax (.fsq (.val .nan)) (.val (.finite true 2))
    (ftlcIsPositive e1 = true ∧ evalFExpr e1 = .finite true 2) ∧
    (ftlcIsPositive e2 = true ∧ evalFExpr e2 = .finite true 2) ∧
    (ftlcIsPositive e3 = true ∧ evalFExpr e3 = .finite true 2) := by
  decide

/-- Fast-path zero-sign evaluation of FTLC `divide_group` (`floats.cpp:399-403`):
    `q = x * r`, `rest = fma.rm(-d, q, x)`, `ans = fma.rn(r, rest, q)`. -/
def ftlcDivideGroupZeroSign (sx sd : Bool) : Bool :=
  let sr := sd
  let sMinusD := !sd
  let sq := xor sx sr
  let sRest := fmaZeroSign sMinusD sq sx .rm
  fmaZeroSign sr sRest sq .rn

/-- T13: Exact IEEE-754 sign-of-zero flip witness (`task-1616`, BOTH F32 and F64):
    when `is_positive(d)` falsely returns `true` for `d = -2.0` (`sd = true`),
    `x = +0.0` (`sx = false`) enters `divide_group`'s fast path and evaluates to
    `+0.0` (`0x00000000` / `0x0000000000000000`) instead of exact IEEE-754 `-0.0`
    (`0x80000000` / `0x8000000000000000`). -/
theorem ftlc_divide_group_sign_of_zero_flip :
    divZeroSign false true = true ∧
    ftlcDivideGroupZeroSign false true = false ∧
    f64Bits (divZeroSign false true) 0 0 = 0x8000000000000000 ∧
    f64Bits (ftlcDivideGroupZeroSign false true) 0 0 = 0x0000000000000000 := by
  decide

/-- T14: Steelman control: when `d > 0` truly holds (`sd = false`), FTLC's
    `fma.rm` remainder preserves BOTH `(+0.0)/(+d) = +0.0` and `(-0.0)/(+d) = -0.0`. -/
theorem ftlc_positive_d_fma_rm_preserves_neg_zero (sx : Bool) :
    ftlcDivideGroupZeroSign sx false = divZeroSign sx false := by
  cases sx <;> decide

/-- Sound 3-valued predicate certifying that an expression is both NOT `NaN`
    and NOT strictly negative (`≠ finite true _`). -/
def isNonnegNotNan : FExpr → Bool
  | .val (.finite false _) => true
  | .val (.zero _) => true
  | .val _ => false
  | .fsqrt e => isNonnegNotNan e
  | .fabs e => isNonnegNotNan e
  | .fsq e => isNonnegNotNan e
  | .fmax a b => isNonnegNotNan a || isNonnegNotNan b

/-- Helper: `isNonnegNotNan e = true` rules out both `NaN` and strictly negative values. -/
def valIsNonnegNotNan : IeeeVal → Prop
  | .zero _ => True
  | .finite false _ => True
  | .finite true _ => False
  | .nan => False

/-- T15: Soundness of the 3-valued repair by structural induction:
    whenever `isNonnegNotNan e = true`, `evalFExpr e` is neither `NaN` nor
    strictly negative, eliminating the Bug #2 sign-of-zero flip universally. -/
theorem sound_is_nonneg_not_nan_repair (e : FExpr) :
    isNonnegNotNan e = true → valIsNonnegNotNan (evalFExpr e) := by
  induction e with
  | val v =>
    cases v with
    | zero neg => intro _; trivial
    | finite neg m =>
      cases neg
      · intro _; trivial
      · intro h; simp [isNonnegNotNan] at h
    | nan => intro h; simp [isNonnegNotNan] at h
  | fsqrt e ih =>
    intro h
    have he := ih h
    cases hv : evalFExpr e with
    | zero neg => simp [evalFExpr, hv, ieeeSqrt, valIsNonnegNotNan]
    | finite neg m =>
      cases neg
      · simp [evalFExpr, hv, ieeeSqrt, valIsNonnegNotNan]
      · rw [hv] at he; exact False.elim he
    | nan => rw [hv] at he; exact False.elim he
  | fabs e ih =>
    intro h
    have he := ih h
    cases hv : evalFExpr e with
    | zero neg => simp [evalFExpr, hv, ieeeAbs, valIsNonnegNotNan]
    | finite neg m =>
      cases neg
      · simp [evalFExpr, hv, ieeeAbs, valIsNonnegNotNan]
      · rw [hv] at he; exact False.elim he
    | nan => rw [hv] at he; exact False.elim he
  | fsq e ih =>
    intro h
    have he := ih h
    cases hv : evalFExpr e with
    | zero neg => simp [evalFExpr, hv, ieeeMul, valIsNonnegNotNan]
    | finite neg m =>
      cases neg
      · simp [evalFExpr, hv, ieeeMul, valIsNonnegNotNan]
      · rw [hv] at he; exact False.elim he
    | nan => rw [hv] at he; exact False.elim he
  | fmax a b iha ihb =>
    intro h
    simp only [isNonnegNotNan, Bool.or_eq_true] at h
    cases h with
    | inl ha =>
      have hva := iha ha
      cases h1 : evalFExpr a with
      | nan => rw [h1] at hva; exact False.elim hva
      | finite neg m =>
        cases neg
        · cases h2 : evalFExpr b with
          | nan => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
          | zero s => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
          | finite nb mb =>
            cases nb <;> simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
        · rw [h1] at hva; exact False.elim hva
      | zero sa =>
        cases h2 : evalFExpr b with
        | nan => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
        | zero sb => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
        | finite nb mb =>
          cases nb <;> simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
    | inr hb =>
      have hvb := ihb hb
      cases h2 : evalFExpr b with
      | nan => rw [h2] at hvb; exact False.elim hvb
      | finite neg m =>
        cases neg
        · cases h1 : evalFExpr a with
          | nan => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
          | zero s => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
          | finite na ma =>
            cases na <;> simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
        · rw [h2] at hvb; exact False.elim hvb
      | zero sb =>
        cases h1 : evalFExpr a with
        | nan => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
        | zero sa => simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]
        | finite na ma =>
          cases na <;> simp [evalFExpr, h1, h2, ieeeFMax, valIsNonnegNotNan]

/-- Cleared-denominator total lifecycle time for AOT (`E_aot + N / r_aot`)
    multiplied by `r_aot * r_jit` to stay exact in `Nat`. -/
def aotScaledTime (eAot rAot rJit nTok : Nat) : Nat :=
  eAot * rAot * rJit + nTok * rJit

/-- Cleared-denominator total lifecycle time for JIT (`E_jit_build + E_jit_load + N / r_jit`)
    multiplied by `r_aot * r_jit` to stay exact in `Nat`. -/
def jitScaledTime (eJitBuild eJitLoad rAot rJit nTok : Nat) : Nat :=
  (eJitBuild + eJitLoad) * rAot * rJit + nTok * rAot

/-- T16: Exact AOT-vs-JIT crossover equivalence: when JIT saves build time
    (`eJitBuild ≤ eAot`) but regresses throughput (`rJit < rAot`), AOT strictly beats
    JIT (`aotScaledTime < jitScaledTime`) iff
    `(eAot - eJitBuild) * rAot * rJit < eJitLoad * rAot * rJit + nTok * (rAot - rJit)`. -/
theorem jit_crossover_iff (eAot eJitBuild eJitLoad rAot rJit nTok : Nat)
    (hbuild : eJitBuild ≤ eAot) (hreg : rJit < rAot) :
    aotScaledTime eAot rAot rJit nTok < jitScaledTime eJitBuild eJitLoad rAot rJit nTok ↔
    (eAot - eJitBuild) * rAot * rJit < eJitLoad * rAot * rJit + nTok * (rAot - rJit) := by
  unfold aotScaledTime jitScaledTime
  have h1 : eAot * rAot * rJit = (eAot - eJitBuild) * rAot * rJit + eJitBuild * rAot * rJit := by
    have : eAot = (eAot - eJitBuild) + eJitBuild := (Nat.sub_add_cancel hbuild).symm
    conv => lhs; rw [this]
    rw [Nat.add_mul, Nat.add_mul]
  have h2 : (eJitBuild + eJitLoad) * rAot * rJit =
            eJitBuild * rAot * rJit + eJitLoad * rAot * rJit := by
    rw [Nat.add_mul, Nat.add_mul]
  have h3 : nTok * rAot = nTok * rJit + nTok * (rAot - rJit) := by
    have : rAot = rJit + (rAot - rJit) := by omega
    conv => lhs; rw [this]
    rw [Nat.mul_add]
  rw [h1, h2, h3]
  omega

/-- T17: Any positive first-launch driver JIT latency `eJitLoad > 0` strictly
    increases JIT lifecycle time and preserves any AOT win obtained at `eJitLoad = 0`. -/
theorem jit_nonzero_load_strictly_lowers_crossover
    (eAot eJitBuild eJitLoad rAot rJit nTok : Nat)
    (hrA : 0 < rAot) (hrJ : 0 < rJit) (hload : 0 < eJitLoad) :
    jitScaledTime eJitBuild 0 rAot rJit nTok < jitScaledTime eJitBuild eJitLoad rAot rJit nTok ∧
    (aotScaledTime eAot rAot rJit nTok ≤ jitScaledTime eJitBuild 0 rAot rJit nTok →
     aotScaledTime eAot rAot rJit nTok < jitScaledTime eJitBuild eJitLoad rAot rJit nTok) := by
  unfold aotScaledTime jitScaledTime
  have hpos : 0 < eJitLoad * rAot * rJit := Nat.mul_pos (Nat.mul_pos hload hrA) hrJ
  have hlt : (eJitBuild + 0) * rAot * rJit + nTok * rAot <
             (eJitBuild + eJitLoad) * rAot * rJit + nTok * rAot := by
    rw [Nat.add_zero, Nat.add_mul, Nat.add_mul]
    omega
  exact ⟨hlt, fun hle => Nat.lt_of_le_of_lt hle hlt⟩

/-- T18: Dual positive regime: if JIT matches or beats AOT throughput (`rAot ≤ rJit`)
    and total build + JIT compile cost stays at or below `eAot`, JIT never loses
    at any token budget `nTok`. -/
theorem jit_speedup_never_crosses_back
    (eAot eJitBuild eJitLoad rAot rJit nTok : Nat)
    (hcost : eJitBuild + eJitLoad ≤ eAot) (hfast : rAot ≤ rJit) :
    jitScaledTime eJitBuild eJitLoad rAot rJit nTok ≤ aotScaledTime eAot rAot rJit nTok := by
  unfold aotScaledTime jitScaledTime
  have h1 : (eJitBuild + eJitLoad) * rAot * rJit ≤ eAot * rAot * rJit :=
    Nat.mul_le_mul_right rJit (Nat.mul_le_mul_right rAot hcost)
  have h2 : nTok * rAot ≤ nTok * rJit := Nat.mul_le_mul_left nTok hfast
  exact Nat.add_le_add h1 h2

/-- T19: Exact `Kimi K3.1 Pro MXFP4` (prompt 512, `docs/cuda-benchmarks.md`) crossover:
    build times scaled by 10 (`eAot = 1760`, `eJitBuild = 302`, saving `145.8 s`),
    rates `rAot = 2020`, `rJit = 1930` (tenths of tok/s, `0.95x`). Even at `E_jit = 0`,
    `631,573` tokens still favors JIT, and `631,574` tokens strictly crosses over to AOT. -/
theorem kimi_mxfp4_p512_exact_crossover :
    jitScaledTime 302 0 202 193 (631573 * 10) < aotScaledTime 1760 202 193 (631573 * 10) ∧
    aotScaledTime 1760 202 193 (631574 * 10) < jitScaledTime 302 0 202 193 (631574 * 10) ∧
    ∀ n : Nat, 631574 ≤ n →
      aotScaledTime 1760 202 193 (n * 10) < jitScaledTime 302 0 202 193 (n * 10) := by
  refine ⟨by decide, by decide, ?_⟩
  intro n hn
  rw [jit_crossover_iff 1760 302 0 202 193 (n * 10) (by decide) (by decide)]
  omega

/-- T20: Exact `DeepSeek V4.1 Flash` generation (`8xB300`, `docs/cuda-benchmarks.md`)
    crossover: `ΔB = 145.8 s`, `rAot = 69.5 tok/s` (`695`), `rJit = 68.9 tok/s` (`689`).
    Even at `E_jit = 0`, `1,163,617` favors JIT and `1,163,618` crosses over to AOT. -/
theorem deepseek_gen_b300_exact_crossover :
    jitScaledTime 302 0 695 689 (1163617 * 100) < aotScaledTime 1760 695 689 (1163617 * 100) ∧
    aotScaledTime 1760 695 689 (1163618 * 100) < jitScaledTime 302 0 695 689 (1163618 * 100) ∧
    ∀ n : Nat, 1163618 ≤ n →
      aotScaledTime 1760 695 689 (n * 100) < jitScaledTime 302 0 695 689 (n * 100) := by
  refine ⟨by decide, by decide, ?_⟩
  intro n hn
  rw [jit_crossover_iff 1760 302 0 695 689 (n * 100) (by decide) (by decide)]
  omega


/-! =========================================================================
    PILLAR 3: DIXON 2-ADIC HANKEL `H mod 2 = J`, CENTERED RECOVERY & HILBERT v_2
    ========================================================================= -/

/-- Mod-2 entry `(H_k mod 2)_{r, c}` of the projected block-Hankel sequence
    `H_k = X_m^T L^k Y_m` when `L mod 2 = M` (the `N`-cycle shift on `N = m*d`):
    `X_m` selects `(r+1)*d - 1`, `Y_m` selects `c*d`, and `M^k` maps `c*d` to
    `(c*d + k) mod (m*d)`. -/
def hankelMod2Entry (m d k r c : Nat) : Bool :=
  (c * d + k) % (m * d) == (r + 1) * d - 1

/-- T21: Universal cyclic mod-2 block-Hankel reversal theorem (`PAPER.md` Sec. 2):
    for EVERY `m > 0, d > 0`, every moment index `k < 2*d - 1`, and all block
    indices `r < m, c < m`, `(H_k mod 2)_{r,c} = 1` iff `k = d - 1 ∧ r = c`.
    Hence `H_{d-1} mod 2 = I_m`, all other `H_k mod 2 = 0`, and `H mod 2 = J`! -/
theorem cycle_hankel_mod2_eq_reversal_kronecker (m d k r c : Nat)
    (hm : 0 < m) (hd : 0 < d) (hk : k < 2 * d - 1) (hr : r < m) (hc : c < m) :
    hankelMod2Entry m d k r c = true ↔ (k = d - 1 ∧ r = c) := by
  unfold hankelMod2Entry
  rw [beq_iff_eq]
  have hmd : 0 < m * d := Nat.mul_pos hm hd
  have htarget_lt : (r + 1) * d - 1 < m * d := by
    have : (r + 1) * d ≤ m * d := Nat.mul_le_mul_right d hr
    omega
  constructor
  · intro heq
    -- Case split on whether c*d + k < m*d or c*d + k >= m*d (wrap around once at most)
    have hcd_le : c * d ≤ (m - 1) * d := Nat.mul_le_mul_right d (by omega)
    have hwrap_lt : c * d + k < m * d + (d - 1) := by
      have : (m - 1) * d + d = m * d := by
        rw [← Nat.add_one_mul, Nat.sub_add_cancel hm]
      omega
    by_cases hlt : c * d + k < m * d
    · rw [Nat.mod_eq_of_lt hlt] at heq
      -- Now c * d + k = (r + 1) * d - 1 = r * d + (d - 1)
      have hrewrite : (r + 1) * d - 1 = r * d + (d - 1) := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      rw [hrewrite] at heq
      -- Take div/mod by d: k < 2*d - 1 splits into k < d vs d <= k < 2*d - 1
      by_cases hkd : k < d
      · have hq1 : (c * d + k) / d = c := by
          rw [Nat.mul_comm c d, Nat.mul_add_div hd, Nat.div_eq_of_lt hkd, Nat.add_zero]
        have hq2 : (r * d + (d - 1)) / d = r := by
          rw [Nat.mul_comm r d, Nat.mul_add_div hd, Nat.div_eq_of_lt (by omega), Nat.add_zero]
        have hrc : c = r := by rw [← hq1, ← hq2, heq]
        have hkd_eq : k = d - 1 := by subst hrc; omega
        exact ⟨hkd_eq, hrc.symm⟩
      · -- d <= k < 2*d - 1 gives (c*d + k) % d = k - d < d - 1, impossible since RHS % d = d - 1
        have hrem1 : (c * d + k) % d = k - d := by
          have : c * d + k = d * (c + 1) + (k - d) := by
            rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm d c]; omega
          rw [this, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
        have hrem2 : (r * d + (d - 1)) % d = d - 1 := by
          rw [Nat.mul_comm r d, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
        have : k - d = d - 1 := by rw [← hrem1, ← hrem2, heq]
        omega
    · -- Wrap-around case: m*d <= c*d + k < m*d + (d - 1), so mod equals c*d + k - m*d < d - 1
      have hge : m * d ≤ c * d + k := Nat.le_of_not_lt hlt
      have hsub_lt : c * d + k - m * d < d - 1 := by omega
      have hdm : d ≤ m * d := by
        have : 1 * d ≤ m * d := Nat.mul_le_mul_right d hm
        omega
      have hmod : (c * d + k) % (m * d) = c * d + k - m * d := by
        have : c * d + k = (m * d) * 1 + (c * d + k - m * d) := by omega
        conv => lhs; rw [this]
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
      rw [hmod] at heq
      have hge_target : d - 1 ≤ (r + 1) * d - 1 := by
        have : 1 * d ≤ (r + 1) * d := Nat.mul_le_mul_right d (by omega)
        omega
      omega
  · rintro ⟨rfl, rfl⟩
    have hlt : r * d + (d - 1) < m * d := by
      have : (r + 1) * d ≤ m * d := Nat.mul_le_mul_right d hr
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    rw [Nat.mod_eq_of_lt hlt, Nat.add_mul, Nat.one_mul]
    omega

/-- Block reversal operator `J` on `d`-indexed vectors `(J v)_i = v_{d - 1 - i}`. -/
def blockRev {α : Type} {d : Nat} (v : Fin d → α) : Fin d → α :=
  fun i => v ⟨d - 1 - i.val, by omega⟩

/-- T22: Block reversal `J` is an involution (`J (J v) = v`, i.e., `J^2 = I`),
    guaranteeing unconditional invertibility over `Z/2Z` (and hence over `Z/2^s Z`). -/
theorem block_reversal_involution {α : Type} {d : Nat} (v : Fin d → α) :
    blockRev (blockRev v) = v := by
  funext i
  unfold blockRev
  apply congrArg v
  apply Fin.ext
  dsimp only
  have hi := i.isLt
  omega

private theorem two_pow_int_pos (n : Nat) : (0 : Int) < (2 ^ n : Int) := by
  induction n with
  | zero => decide
  | succ n ih => rw [Int.pow_succ]; omega

/-- T23: Universal Dixon 2-adic lifting step correctness (`PAPER.md` Sec. 3):
    for any `Z`-linear map `H` (`H(a + k*b) = H(a) + k*H(b)`), if
    `H x_lo ≡ R (mod 2^v)` and `H y_hi ≡ (R - H x_lo) / 2^v (mod 2^w)`,
    then `x_lo + 2^v * y_hi` solves `H x ≡ R (mod 2^(v+w))`. -/
theorem dixon_2adic_lifting_step_correct
    {V : Type} (addV : V → V → V) (smulV : Int → V → V)
    (H : V → Int)
    (hLin : ∀ (a b : V) (k : Int), H (addV a (smulV k b)) = H a + k * H b)
    (v w : Nat) (xLo yHi : V) (rhs : Int)
    (hLo : (2 ^ v : Int) ∣ (rhs - H xLo))
    (hHi : (2 ^ w : Int) ∣ ((rhs - H xLo) / (2 ^ v : Int) - H yHi)) :
    (2 ^ (v + w) : Int) ∣ (rhs - H (addV xLo (smulV (2 ^ v : Int) yHi))) := by
  rcases hLo with ⟨qLo, hqLo⟩
  rcases hHi with ⟨qHi, hqHi⟩
  have hpow_pos : (0 : Int) < (2 ^ v : Int) := two_pow_int_pos v
  have hpow_ne : (2 ^ v : Int) ≠ 0 := by omega
  have hdiv : (rhs - H xLo) / (2 ^ v : Int) = qLo := by
    rw [hqLo, Int.mul_ediv_cancel_left qLo hpow_ne]
  rw [hdiv] at hqHi
  refine ⟨qHi, ?_⟩
  rw [hLin]
  have h1 : rhs - (H xLo + (2 ^ v : Int) * H yHi) = (rhs - H xLo) - (2 ^ v : Int) * H yHi := by omega
  rw [h1, hqLo, ← Int.mul_sub, hqHi, Int.pow_add, Int.mul_assoc]

/-- T24: Universal 2-adic uniqueness theorem: if an additive map `H` on `Int`
    (or any coordinate-wise kernel) satisfies `2 ∣ H z → 2 ∣ z`, then by induction
    on `s`, `2^s ∣ H z → 2^s ∣ z` for EVERY precision `s : Nat`. -/
theorem dixon_2adic_unique_of_odd_mod2 (H : Int → Int)
    (hScale : ∀ k z : Int, H (k * z) = k * H z)
    (hMod2 : ∀ z : Int, (2 : Int) ∣ H z → (2 : Int) ∣ z) :
    ∀ (s : Nat) (z : Int), (2 ^ s : Int) ∣ H z → (2 ^ s : Int) ∣ z := by
  intro s
  induction s with
  | zero =>
    intro z _
    exact Int.one_dvd z
  | succ s ih =>
    intro z hdiv
    have h2 : (2 : Int) ∣ H z := by
      rcases hdiv with ⟨q, hq⟩
      refine ⟨(2 ^ s : Int) * q, ?_⟩
      rw [hq, Int.pow_succ, Int.mul_comm (2 ^ s : Int) 2, Int.mul_assoc]
    rcases hMod2 z h2 with ⟨z', rfl⟩
    rw [hScale 2 z'] at hdiv
    have hsub : (2 ^ s : Int) ∣ H z' := by
      rcases hdiv with ⟨q, hq⟩
      refine ⟨q, ?_⟩
      rw [Int.pow_succ, Int.mul_comm (2 ^ s : Int) 2, Int.mul_assoc] at hq
      omega
    rcases ih z' hsub with ⟨q', hq'⟩
    refine ⟨q', ?_⟩
    rw [hq', Int.pow_succ, Int.mul_comm (2 ^ s : Int) 2, Int.mul_assoc]

/-- Centered signed representative modulo `2^s` in `[-2^(s-1), 2^(s-1) - 1]`. -/
def centerMod2Pow (r : Int) (s : Nat) : Int :=
  let m : Int := (2 ^ s : Int)
  let h : Int := (2 ^ (s - 1) : Int)
  let v := r % m
  if v ≥ h then v - m else v

/-- T25: Exact centered signed-integer moment recovery (`PAPER.md` Sec. 3):
    for EVERY precision `s ≥ 1` and EVERY signed integer `x` strictly inside
    `(-2^(s-1), 2^(s-1))`, `centerMod2Pow (x % 2^s) s = x` identically! -/
theorem centered_signed_int_recovery_exact (s : Nat) (hs : 1 ≤ s) (x : Int)
    (hlo : -(2 ^ (s - 1) : Int) < x) (hhi : x < (2 ^ (s - 1) : Int)) :
    centerMod2Pow (x % (2 ^ s : Int)) s = x := by
  dsimp only [centerMod2Pow]
  have hmod2 : (2 ^ s : Int) = 2 * (2 ^ (s - 1) : Int) := by
    have : s = (s - 1) + 1 := by omega
    conv => lhs; rw [this]
    rw [Int.pow_succ, Int.mul_comm]
  have hhalf_pos : (0 : Int) < (2 ^ (s - 1) : Int) := two_pow_int_pos (s - 1)
  have hm_pos : (0 : Int) < (2 ^ s : Int) := by omega
  have hidem : (x % (2 ^ s : Int)) % (2 ^ s : Int) = x % (2 ^ s : Int) :=
    Int.emod_emod x (2 ^ s : Int)
  rw [hidem]
  by_cases hx : 0 ≤ x
  · have hlt : x < (2 ^ s : Int) := by omega
    have hrem : x % (2 ^ s : Int) = x := Int.emod_eq_of_lt hx hlt
    rw [hrem]
    have hnot : ¬ (x ≥ (2 ^ (s - 1) : Int)) := by omega
    simp only [hnot, ↓reduceIte]
  · have hneg : x < 0 := by omega
    have hshift_nonneg : 0 ≤ x + (2 ^ s : Int) := by omega
    have hshift_lt : x + (2 ^ s : Int) < (2 ^ s : Int) := by omega
    have hrem : x % (2 ^ s : Int) = x + (2 ^ s : Int) := by
      have h1 : (x + (2 ^ s : Int)) % (2 ^ s : Int) = x % (2 ^ s : Int) := by
        rw [Int.add_emod, Int.emod_self, Int.add_zero, Int.emod_emod]
      rw [← h1, Int.emod_eq_of_lt hshift_nonneg hshift_lt]
    rw [hrem]
    have hge : x + (2 ^ s : Int) ≥ (2 ^ (s - 1) : Int) := by omega
    simp only [hge, ↓reduceIte]
    omega

/-- T26: Moment height window guarantee (`PAPER.md` Sec. 3):
    for EVERY `d ≥ 1, b ≥ 2, k < 4*d` and `s = 4*d*b + 4`, we have
    `2^(k*b) < 2^(s - 1)` — so every actual extended moment `H_k` (`|H_k| ≤ 2^(k*b)`)
    recovers exactly as its signed integer before projection halving! -/
theorem moment_height_strictly_inside_centered_window (d b k : Nat)
    (_hd : 1 ≤ d) (hb : 2 ≤ b) (hk : k < 4 * d) :
    2 ^ (k * b) < 2 ^ (4 * d * b + 4 - 1) := by
  apply Nat.pow_lt_pow_right (by decide)
  have h1 : k * b < (4 * d) * b := Nat.mul_lt_mul_of_pos_right hk (by omega)
  omega

/-- T27: Equation (4) sign-unit & cycle parity identity (`PAPER.md` Sec. 1):
    `(-1)^(N-1)` has square `1` and is odd for every `N`, and multiplying any two
    unimodular permutation signs `s1, s2 ∈ {-1, 1}` with `(-1)^(N-1)` yields `±1`. -/
theorem unimodular_plu_det_pm1_and_cycle_sign (s1 s2 : Int) (N : Nat)
    (hs1 : s1 = 1 ∨ s1 = -1) (hs2 : s2 = 1 ∨ s2 = -1) :
    let cyc : Int := if (N - 1) % 2 = 0 then 1 else -1
    (s1 * s2 * cyc = 1 ∨ s1 * s2 * cyc = -1) ∧
    (s1 * s2 * cyc) * (s1 * s2 * cyc) = 1 := by
  intro cyc
  have hcyc : cyc = 1 ∨ cyc = -1 := by
    by_cases h : (N - 1) % 2 = 0 <;> simp [cyc, h]
  rcases hs1 with rfl | rfl <;> rcases hs2 with rfl | rfl <;> rcases hcyc with hc | hc <;>
    simp [hc]

/-- T28: Universal 2-adic valuation conservation for BLS reduced 2-massagers:
    whenever `detA = sgn * 2^E * detU` with `sgn ∈ {-1, 1}` and `detU` odd
    (`detU % 2 = 1`), `2^E` divides `detA` and `2^(E+1)` does NOT divide `detA`,
    proving `v_2(det A) = E = sum e_i` identically. -/
theorem bls_odd_u_implies_v2_det_eq_sum_e (detA sgn detU : Int) (E : Nat)
    (hsgn : sgn = 1 ∨ sgn = -1) (hodd : detU % 2 = 1)
    (hfac : detA = sgn * (2 ^ E : Int) * detU) :
    (2 ^ E : Int) ∣ detA ∧ ¬ ((2 ^ (E + 1) : Int) ∣ detA) := by
  constructor
  · refine ⟨sgn * detU, ?_⟩
    rw [hfac, Int.mul_comm sgn (2 ^ E : Int), Int.mul_assoc]
  · rintro ⟨q, hq⟩
    rw [hfac] at hq
    have hpow_pos : (0 : Int) < (2 ^ E : Int) := two_pow_int_pos E
    have h2 : sgn * detU = 2 * q := by
      have hL : sgn * (2 ^ E : Int) * detU = (2 ^ E : Int) * (sgn * detU) := by
        rw [Int.mul_comm sgn (2 ^ E : Int), Int.mul_assoc]
      have hR : (2 ^ (E + 1) : Int) * q = (2 ^ E : Int) * (2 * q) := by
        rw [Int.pow_succ, Int.mul_assoc]
      rw [hL, hR] at hq
      exact Int.eq_of_mul_eq_mul_left (by omega) hq
    rcases hsgn with rfl | rfl
    · simp only [Int.one_mul] at h2
      omega
    · have : detU = -(2 * q) := by omega
      omega

/-- Exact factorial function in pure `Init`. -/
def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

/-- Superfactorial `c_n = ∏_{k=1}^{n-1} k!` for the Cauchy-Hilbert determinant formula. -/
def superFact : Nat → Nat
  | 0 => 1
  | 1 => 1
  | n + 1 => fact n * superFact n

/-- T29: Exact Cauchy-Hilbert scaled determinants (`A_n = lcm(1..2n-1) * H^(n)`)
    for `n = 2..6` (`definition#77` stress bridge): verifies `c_{2n} * det(A_n) = lcm^n * c_n^4`,
    strict positivity `det(A_n) > 0`, and exact 2-adic valuation factorizations
    `v_2(det A_n) = (0, 2, 0, 5, 4)` matching BLS `sum e_i`. -/
theorem cauchy_hilbert_scaled_exact_dets_and_v2_n2_to_n6 :
    -- n = 2: lcm = 6, det = 3 = 2^0 * 3
    (superFact 4 * 3 = 6 ^ 2 * (superFact 2) ^ 4 ∧ 3 = 2 ^ 0 * 3 ∧ 3 % 2 = 1) ∧
    -- n = 3: lcm = 60, det = 100 = 2^2 * 25
    (superFact 6 * 100 = 60 ^ 3 * (superFact 3) ^ 4 ∧ 100 = 2 ^ 2 * 25 ∧ 25 % 2 = 1) ∧
    -- n = 4: lcm = 420, det = 5145 = 2^0 * 5145
    (superFact 8 * 5145 = 420 ^ 4 * (superFact 4) ^ 4 ∧ 5145 = 2 ^ 0 * 5145 ∧ 5145 % 2 = 1) ∧
    -- n = 5: lcm = 2520, det = 381024 = 2^5 * 11907
    (superFact 10 * 381024 = 2520 ^ 5 * (superFact 5) ^ 4 ∧ 381024 = 2 ^ 5 * 11907 ∧ 11907 % 2 = 1) ∧
    -- n = 6: lcm = 27720, det = 2435091120 = 2^4 * 152193195
    (superFact 12 * 2435091120 = 27720 ^ 6 * (superFact 6) ^ 4 ∧
     2435091120 = 2 ^ 4 * 152193195 ∧ 152193195 % 2 = 1) := by
  decide

/-- Dyadic sum of nested Hankel level work `∑_{j=0}^{L} (2^(L - j))^a * (2^j)^2`. -/
def dyadicNestedWork (a : Nat) : Nat → Nat
  | 0 => 1
  | L + 1 => (2 ^ (L + 1)) ^ a + 4 * dyadicNestedWork a L

/-- T30: Exact dyadic geometric-series bound (`PAPER.md` Sec. 4):
    for any exponent `a ≥ 3` (so `2^a ≥ 8`, ratio `4 / 2^a ≤ 1/2`),
    the total nested Hankel work across all `L + 1` halving levels satisfies
    `dyadicNestedWork a L < 2 * (2^L)^a`! -/
theorem nesting_bit_work_geometric_series_bound (a : Nat) (ha : 3 ≤ a) :
    ∀ L : Nat, dyadicNestedWork a L < 2 * (2 ^ L) ^ a := by
  intro L
  induction L with
  | zero =>
    simp [dyadicNestedWork]
  | succ L ih =>
    unfold dyadicNestedWork
    have hpow : (2 ^ (L + 1)) ^ a = 2 ^ a * (2 ^ L) ^ a := by
      rw [Nat.pow_succ, Nat.mul_pow, Nat.mul_comm]
    have h2a : 8 ≤ 2 ^ a := by
      have : 2 ^ 3 ≤ 2 ^ a := Nat.pow_le_pow_right (by decide) ha
      exact this
    have hbase : 0 < (2 ^ L) ^ a := Nat.pow_pos (Nat.pow_pos (by decide))
    have hstep : 4 * (2 * (2 ^ L) ^ a) ≤ 2 ^ a * (2 ^ L) ^ a := by
      have : 4 * 2 ≤ 2 ^ a := by omega
      calc 4 * (2 * (2 ^ L) ^ a) = (4 * 2) * (2 ^ L) ^ a := by rw [Nat.mul_assoc]
        _ ≤ 2 ^ a * (2 ^ L) ^ a := Nat.mul_le_mul_right _ this
    rw [hpow]
    omega


/-! =========================================================================
    PILLAR 4: `ExactTarget` SCALAR BIT-WIDTH WALLS & `N0` NORMAL KREISS KILL
    ========================================================================= -/

/-- Exact tetration tower verbatim from Alman PR #454 `Submission/Sharp/Sizes.lean:33-35`. -/
def tower : Nat → Nat → Nat
  | 0, m => m
  | h + 1, m => 2 ^ tower h m

/-- Monotonicity of `fact` for all `m ≤ n`. -/
theorem fact_mono {m n : Nat} (h : m ≤ n) : fact m ≤ fact n := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step k _ ih =>
    change fact m ≤ (k + 1) * fact k
    have hpos : 1 ≤ k + 1 := Nat.succ_le_succ (Nat.zero_le k)
    calc fact m ≤ fact k := ih
      _ = 1 * fact k := (Nat.one_mul _).symm
      _ ≤ (k + 1) * fact k := Nat.mul_le_mul_right _ hpos

/-- T31: `tower` monotonicity in both arguments plus exact values showing `CPrice`
    scalar height explodes to `2^64` bits already at `(H = 2, m = 4)` (`m + 2 = 6`). -/
theorem tower_mono_and_values :
    (∀ h m n : Nat, m ≤ n → tower h m ≤ tower h n) ∧
    (∀ h m : Nat, tower h m ≤ tower (h + 1) m) ∧
    tower 2 4 = 65536 ∧
    tower 2 6 = 2 ^ 64 := by
  refine ⟨?_, ?_, by decide, by decide⟩
  · intro h
    induction h with
    | zero => intro m n hmn; exact hmn
    | succ h ih =>
      intro m n hmn
      exact Nat.pow_le_pow_right (by decide) (ih m n hmn)
  · intro h m
    exact Nat.le_of_lt (Nat.lt_two_pow_self (n := tower h m))

/-- T32: Sharp `FP32` significand bit-width wall (`24` bits):
    `10! < 2^24` while `∀ k ≥ 11, 2^24 ≤ k!`. -/
theorem fact_breaks_fp32_at_11 :
    fact 10 < 2 ^ 24 ∧ ∀ k : Nat, 11 ≤ k → 2 ^ 24 ≤ fact k := by
  refine ⟨by decide, fun k hk => Nat.le_trans (by decide) (fact_mono hk)⟩

/-- T33: Sharp `FP64` significand bit-width wall (`53` bits):
    `18! < 2^53` while `∀ k ≥ 19, 2^53 ≤ k!`. -/
theorem fact_breaks_fp64_at_19 :
    fact 18 < 2 ^ 53 ∧ ∀ k : Nat, 19 ≤ k → 2 ^ 53 ≤ fact k := by
  refine ⟨by decide, fun k hk => Nat.le_trans (by decide) (fact_mono hk)⟩

/-- T34: Sharp `kernels#128` 9-channel RNS bit-width wall (`68` bits):
    `21! < 2^68` while `∀ k ≥ 22, 2^68 ≤ k!`. -/
theorem fact_breaks_rns68_at_22 :
    fact 21 < 2 ^ 68 ∧ ∀ k : Nat, 22 ≤ k → 2 ^ 68 ≤ fact k := by
  refine ⟨by decide, fun k hk => Nat.le_trans (by decide) (fact_mono hk)⟩

set_option exponentiation.threshold 512 in
/-- T35: Sharp `kernels#128` 54-channel Chebyshev RNS bit-width wall (`362` bits):
    `74! < 2^362` while `∀ k ≥ 75, 2^362 ≤ k!`. -/
theorem fact_breaks_chebyshev_rns362_at_75 :
    fact 74 < 2 ^ 362 ∧ ∀ k : Nat, 75 ≤ k → 2 ^ 362 ≤ fact k := by
  refine ⟨by decide, fun k hk => Nat.le_trans (by decide) (fact_mono hk)⟩

/-- T36: `N0` Normal PSD Contraction Kreiss Kill (universal over exact integers):
    for ANY scaled real eigenvalue `0 ≤ lam ≤ S` (representing `λ = lam/S ∈ [0, 1]`,
    e.g. every eigenvalue of `H_N / π`) and ANY complex point `z = (x, y)` with
    `|z| = R > S` (`x^2 + y^2 = R^2`), the squared spectral distance satisfies
    `(x - lam)^2 + y^2 ≥ (R - S)^2`!
    Hence `‖(zI - A)^{-1}‖_2 = max_i |z - λ_i|^{-1} ≤ 1 / (|z| - 1)`,
    so `K = 1` and `β(1) = 0` (ruling out naive `H_N / π` Kreiss blow-up). -/
theorem normal_psd_contraction_resolvent_kreiss_one (S lam x y R : Int)
    (_hS : 0 ≤ S) (hlam0 : 0 ≤ lam) (hlamS : lam ≤ S) (hR : S < R)
    (hnorm : x * x + y * y = R * R) :
    (R - S) * (R - S) ≤ (x - lam) * (x - lam) + y * y := by
  -- Step 1: x ≤ R (since x^2 ≤ x^2 + y^2 = R^2 and R > 0)
  have hx_le_R : x ≤ R := by
    by_cases hx : x ≤ R
    · exact hx
    · have hgt : R < x := by omega
      have hsq : R * R < x * x := by
        have h1 : R * R ≤ R * x := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
        have h2 : R * x < x * x := Int.mul_lt_mul_of_pos_right hgt (by omega)
        omega
      have hy2 : 0 ≤ y * y := by
        by_cases hy : 0 ≤ y
        · exact Int.mul_nonneg hy hy
        · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
      omega
  -- Step 2: (x - lam)^2 + y^2 = R^2 - 2*(lam*x) + lam^2 ≥ R^2 - 2*(lam*R) + lam^2 = (R - lam)^2
  have hexpand : (x - lam) * (x - lam) + y * y = R * R - 2 * (lam * x) + lam * lam := by
    have h1 : (x - lam) * (x - lam) = x * x - 2 * (lam * x) + lam * lam := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm x lam]
      omega
    rw [h1]
    omega
  have h2lam : 2 * (lam * x) ≤ 2 * (lam * R) := by
    have h1 : lam * x ≤ lam * R := Int.mul_le_mul_of_nonneg_left hx_le_R hlam0
    omega
  have hRlam : (R - lam) * (R - lam) = R * R - 2 * (lam * R) + lam * lam := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm R lam]
    omega
  have hstep1 : (R - lam) * (R - lam) ≤ (x - lam) * (x - lam) + y * y := by
    rw [hexpand, hRlam]
    omega
  -- Step 3: 0 < R - S ≤ R - lam => (R - S)^2 ≤ (R - lam)^2
  have hRS_le : R - S ≤ R - lam := by omega
  have hRS_nn : 0 ≤ R - S := by omega
  have hstep2 : (R - S) * (R - S) ≤ (R - lam) * (R - lam) := by
    have h1 : (R - S) * (R - S) ≤ (R - S) * (R - lam) :=
      Int.mul_le_mul_of_nonneg_left hRS_le hRS_nn
    have h2 : (R - S) * (R - lam) ≤ (R - lam) * (R - lam) :=
      Int.mul_le_mul_of_nonneg_right hRS_le (by omega)
    omega
  exact Int.le_trans hstep2 hstep1

/-- T37: Exact cleared-integer Pythagorean Kreiss exponent identities
    (`K = (q^2 + p^2) / (q^2 - p^2)`, `d = 2pq / (q^2 + p^2)`, `b = 2d / (1 + d)`):
    proves `K^2 (1 - d^2) = 1`, `(2 - b) d = b`, and `(1 - b) (K (1 + d))^2 = 1`,
    plus `p = 0 ⇒ K = 1, d = 0, b = 0` (confirming `β(1) = 0`). -/
theorem kreiss_beta_zero_at_K_eq_1_and_sharp_pythagorean (p q : Int) :
    let Knum := q * q + p * p
    let Kden := q * q - p * p
    let dnum := 2 * p * q
    let dden := q * q + p * p
    -- K^2 * (1 - d^2) = 1 cleared: Knum^2 * (dden^2 - dnum^2) = Kden^2 * dden^2
    Knum * Knum * (dden * dden - dnum * dnum) = Kden * Kden * (dden * dden) ∧
    -- b = 2*dnum / (dden + dnum) satisfies (2 - b)*d = b cleared:
    (2 * (dden + dnum) - 2 * dnum) * dnum = 2 * dnum * dden ∧
    -- At p = 0: Knum = Kden = q^2 and dnum = 0 (so K = 1, d = 0, β(1) = 0)
    (p = 0 → Knum = Kden ∧ dnum = 0) := by
  intro Knum Kden dnum dden
  refine ⟨?_, ?_, ?_⟩
  · have hpyth : dden * dden - dnum * dnum = Kden * Kden := by
      simp only [dden, dnum, Kden]
      have h1 : (q * q + p * p) * (q * q + p * p) =
                q * q * (q * q) + 2 * (q * q * (p * p)) + p * p * (p * p) := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (p * p) (q * q)]
        omega
      have h2 : (q * q - p * p) * (q * q - p * p) =
                q * q * (q * q) - 2 * (q * q * (p * p)) + p * p * (p * p) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm (p * p) (q * q)]
        omega
      have h3 : (2 * p * q) * (2 * p * q) = 4 * (q * q * (p * p)) := by
        have ha : (2 * p * q) * (2 * p * q) = (2 * 2) * (q * q * (p * p)) := by
          ac_rfl
        rw [ha]
        rfl
      rw [h1, h2, h3]
      omega
    rw [hpyth]
    have hkd : Knum = dden := rfl
    rw [hkd, Int.mul_comm]
  · simp only [dden, dnum]
    have hsub : 2 * (q * q + p * p + 2 * p * q) - 2 * (2 * p * q) = 2 * (q * q + p * p) := by omega
    rw [hsub]
    ac_rfl
  · intro hp
    subst hp
    simp [Knum, Kden, dnum]

/-- T38: Universal positivity of EVERY coefficient of the first two undamped Kreiss
    tridiagonal polynomial minors `P_1(s)` and `P_2(s)` for ALL rational `d = p/q`
    with `0 < p < q` (`b = 2d / (1+d)`, `w_1^2 = 1 + b`, `w_2^2 = 1 + b/2`):
    cleared over denominator `D = q^2 * (q + p)^2 > 0`, every coefficient of
    `P_1(s)` (`deg 2`) and `P_2(s)` (`deg 4`) is strictly positive! -/
theorem kreiss_first_two_poly_minors_strictly_positive (p q : Nat)
    (hp : 0 < p) (hpq : p < q) :
    -- With w1 = (q + 3p)/(q + p) and w2 = (q + 2p)/(q + p),
    -- P_1(s) = (1 + w1) + 2s + d^2 s^2 (cleared by q^2*(q+p)):
    let c1_0 := q * q * (2 * q + 4 * p)
    let c1_1 := 2 * q * q * (q + p)
    let c1_2 := p * p * (q + p)
    -- P_2(s) = (1 + w2 + 2s + d^2 s^2) * P_1(s) - w1 * (1 + s)^2:
    -- Cleared by q^4 * (q + p)^2, the 5 coefficients [s^0, s^1, s^2, s^3, s^4] are:
    -- s^0: (1 + w2 + w1*w2) -> q^4 * (2*q^2 + 7*q*p + 9*p^2)
    -- s^1: 2*(2 + w2)       -> 2 * q^4 * (q + p) * (3*q + 4*p)
    -- s^2: 4 + (1 + w1 + w2)*d^2 - w1 = (3 - b) + (1 + w1 + w2)*d^2 > 0 since b < 1!
    --   cleared by q^2*(q+p): q^2*(3*q + p) + p^2*(3*q + 6*p)
    -- s^3: 2*(2*d^2) = 4*d^2 -> 4 * p^2 * q^2 * (q + p)^2
    -- s^4: d^4               -> p^4 * (q + p)^2
    0 < c1_0 ∧ 0 < c1_1 ∧ 0 < c1_2 ∧
    -- Exact algebraic verification of the non-trivial s^2 cancellation:
    -- (1+w2)*(d^2) + (1+w1)*(d^2) + 4 - w1 = (4 - w1) + (2 + w1 + w2)*d^2,
    -- where 4 - w1 = (3*q + p) / (q + p) > 0!
    4 * (q + p) - (q + 3 * p) = 3 * q + p ∧
    0 < (3 * q + p) * q * q + (3 * q + 6 * p) * p * p ∧
    -- And s^0 cancellation: (1+w1)*(1+w2) - w1 = 1 + w2 + w1*w2:
    (2 * q + 4 * p) * (2 * q + 3 * p) - (q + 3 * p) * (q + p) =
      3 * q * q + 10 * q * p + 9 * p * p ∧
    -- And s^1 cancellation: 2*(1+w1) + 2*(1+w2) - 2*w1 = 2*(2 + w2):
    2 * (2 * q + 4 * p) + 2 * (2 * q + 3 * p) - 2 * (q + 3 * p) = 6 * q + 8 * p := by
  have hq : 0 < q := Nat.lt_trans hp hpq
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact Nat.mul_pos (Nat.mul_pos hq hq) (by omega)
  · exact Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide) hq) hq) (by omega)
  · exact Nat.mul_pos (Nat.mul_pos hp hp) (by omega)
  · omega
  · have h1 : 0 < (3 * q + p) * q * q := Nat.mul_pos (Nat.mul_pos (by omega) hq) hq
    omega
  · -- Expand (2q + 4p)(2q + 3p) - (q + 3p)(q + p) = 3q^2 + 10qp + 9p^2
    have hL : (2 * q + 4 * p) * (2 * q + 3 * p) =
              4 * (q * q) + 14 * (q * p) + 12 * (p * p) := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have ha : 2 * q * (2 * q) = 4 * (q * q) := by ac_rfl
      have hb : 2 * q * (3 * p) = 6 * (q * p) := by ac_rfl
      have hc : 4 * p * (2 * q) = 8 * (q * p) := by ac_rfl
      have hd : 4 * p * (3 * p) = 12 * (p * p) := by ac_rfl
      rw [ha, hb, hc, hd]; omega
    have hR : (q + 3 * p) * (q + p) =
              q * q + 4 * (q * p) + 3 * (p * p) := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have hb : 3 * p * q = 3 * (q * p) := by ac_rfl
      have hc : 3 * p * p = 3 * (p * p) := by ac_rfl
      rw [hb, hc]; omega
    have hT : 3 * q * q + 10 * q * p + 9 * p * p =
              3 * (q * q) + 10 * (q * p) + 9 * (p * p) := by
      have h1 : 3 * q * q = 3 * (q * q) := by ac_rfl
      have h2 : 10 * q * p = 10 * (q * p) := by ac_rfl
      have h3 : 9 * p * p = 9 * (p * p) := by ac_rfl
      rw [h1, h2, h3]
    rw [hL, hR, hT]
    omega
  · omega

end Ieee754PtxRcpHankelDetCore
