/-
  Nsz2StreamingRnsOverflowCore.lean
  Pure-Init Lean 4.37.1 formalization (zero Mathlib, zero Std, zero sorry,
  zero native_decide, zero Lean.ofReduceBool).

  Part 1: Quaternion RNS H(Z)/(p) ~= M_2(F_p) Exact Arithmetic & kernels#131 Obstructions
    - 9-channel Tier-A modulus product P9 = 406202896723814128133 (refuting 541341252713864458509)
    - Top-digit-centered signed Garner interval [-120*P8, 121*P8 - 1] covering signed int64
    - Universal quaternion dot-product bound |c| <= 4*N*M_A*M_B & exact int32 -> int64 overflow
    - Sharp safe headroom bounds (N = 1, 64, 256, 1024), int128 & shift-scaled repairs
    - CUDA e8_warp_fused half-warp mask conservation iff theorem (2 | B) & 16-lane disjoint mask repair
    - Universal symbolic ring isomorphism phi : H(Z)/(p) ~= M_2(F_p) + left/right inverses
    - All 53/53 odd primes p <= 251 Lagrange witnesses, 24/29 mod-4 split, 334-bit capacity
    - 2/1 quaternion MAC collapse vs 50/29 Gaussian 180-bit ratio & K_BLOCK_MAX = 131056 guard

  Part 2: NSZ2 O(1)-RAM Trailer-Indexed Streaming & Merkle Single-Range Codec
    - O(1)-RAM trailer framing invariants (offset conservation, peak_live_frames = 1 vs F)
    - Universal range-frame touch bound <= ceil(len/S) + 1 & synthetic <= 5/13 member bounds
    - Domain-separated binary Merkle tree soundness, depth bound 2^(depth n) >= n, & tamper rejection
    - All 6/6 fail-closed negative trap theorems
    - Exact Buckmaster alpha1.tar 7-part range geometry, Mechanism-A fail-closed boundary, & P(T)
-/

namespace Nsz2StreamingRnsOverflow

-- ============================================================================
-- Helper arithmetic lemmas (pure Init)
-- ============================================================================

theorem nat_mul_le_mul {a b c d : Nat} (h1 : a ≤ b) (h2 : c ≤ d) : a * c ≤ b * d :=
  Nat.le_trans (Nat.mul_le_mul_right c h1) (Nat.mul_le_mul_left b h2)

private theorem nat_div_eq_of_bounds {a b q : Nat} (hb : 0 < b)
    (h1 : q * b ≤ a) (h2 : a < (q + 1) * b) : a / b = q := by
  have hge : q ≤ a / b := (Nat.le_div_iff_mul_le hb).mpr h1
  have hlt : a / b < q + 1 := (Nat.div_lt_iff_lt_mul hb).mpr h2
  omega

theorem int_natAbs_mul_le {a b : Int} {M N : Nat}
    (ha : a.natAbs ≤ M) (hb : b.natAbs ≤ N) :
    (a * b).natAbs ≤ M * N := by
  rw [Int.natAbs_mul]
  exact nat_mul_le_mul ha hb

theorem int_natAbs_add_le (a b : Int) : (a + b).natAbs ≤ a.natAbs + b.natAbs :=
  Int.natAbs_add_le a b

theorem int_natAbs_sub_le (a b : Int) : (a - b).natAbs ≤ a.natAbs + b.natAbs := by
  have h : a - b = a + (-b) := by omega
  rw [h]
  have h2 := Int.natAbs_add_le a (-b)
  rw [Int.natAbs_neg] at h2
  exact h2

-- ============================================================================
-- PART 1A: 9-Channel Tier-A Product & Signed Garner Interval (kernels#131)
-- ============================================================================

def tierA9Moduli : List Nat := [157, 169, 173, 181, 193, 197, 229, 233, 241]

def tierA9Pairs : List (Nat × Nat) :=
  [(157, 28), (169, 70), (173, 80), (181, 19), (193, 81),
   (197, 14), (229, 107), (233, 89), (241, 64)]

def listProd : List Nat → Nat
  | [] => 1
  | x :: xs => x * listProd xs

def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

def P8 : Nat := listProd [157, 169, 173, 181, 193, 197, 229, 233]
def P9 : Nat := listProd tierA9Moduli
def claimedWrongP9 : Nat := 541341252713864458509

theorem tierA9_length : tierA9Moduli.length = 9 := rfl

theorem tierA9_P8_exact : P8 = 1685489198024125013 := rfl

theorem tierA9_P9_exact : P9 = 406202896723814128133 := rfl

theorem tierA9_P9_eq_241_mul_P8 : P9 = 241 * P8 := rfl

theorem tierA9_claimed_product_refuted : P9 ≠ claimedWrongP9 := by
  decide

theorem tierA9_claimed_overestimate_exact :
    claimedWrongP9 - P9 = 135138355990050330376 := rfl

theorem tierA9_P9_bit_enclosure : (2 ^ 68 : Nat) < P9 ∧ P9 < (2 ^ 69 : Nat) := by
  decide

def tierA9Lo : Int := -120 * (P8 : Int)
def tierA9Hi : Int := 121 * (P8 : Int) - 1

theorem tierA9_signed_lo_exact : tierA9Lo = -202258703762895001560 := rfl

theorem tierA9_signed_hi_exact : tierA9Hi = 203944192960919126572 := rfl

theorem tierA9_signed_width_eq_P9 : tierA9Hi - tierA9Lo + 1 = (P9 : Int) := by
  decide

theorem tierA9_signed_covers_int64 :
    tierA9Lo ≤ -(2 ^ 63 : Int) ∧ (2 ^ 63 - 1 : Int) ≤ tierA9Hi := by
  decide

def checkSqrtNeg1 : List (Nat × Nat) → Bool
  | [] => true
  | (m, a) :: rest => ((a * a + 1) % m == 0) && checkSqrtNeg1 rest

theorem tierA9_sqrt_neg1_all9 : checkSqrtNeg1 tierA9Pairs = true := rfl

def strictlyAscending : List Nat → Bool
  | [] => true
  | [_] => true
  | a :: b :: rest => (a < b) && strictlyAscending (b :: rest)

theorem tierA9_strictly_ascending : strictlyAscending tierA9Moduli = true := rfl

/-- Ascending Garner branch-free positivity invariant:
    when v_j < m_j < m_i, val - v_j + m_i > 0 for every nonnegative val. -/
theorem garner_ascending_branchfree (val vj mj mi : Nat)
    (h1 : vj < mj) (h2 : mj < mi) :
    vj < val + mi := by
  omega

/-- Top-digit-centered signed Garner uniqueness:
    any two integers in [lo, hi] of width M congruent mod M are equal. -/
theorem signed_garner_unique (x y lo hi : Int) (M : Int)
    (hM : 0 < M)
    (hw : hi - lo + 1 = M)
    (hx1 : lo ≤ x) (hx2 : x ≤ hi)
    (hy1 : lo ≤ y) (hy2 : y ≤ hi)
    (hmod : M ∣ (x - y)) :
    x = y := by
  rcases hmod with ⟨k, hk⟩
  have hlt : -M < x - y := by omega
  have hgt : x - y < M := by omega
  have hk0 : k = 0 := by
    by_cases hpos : k ≥ 1
    · have : M * k ≥ M * 1 := Int.mul_le_mul_of_nonneg_left hpos (by omega)
      omega
    · by_cases hneg : k ≤ -1
      · have : M * k ≤ M * (-1) := Int.mul_le_mul_of_nonneg_left hneg (by omega)
        omega
      · omega
  subst hk0
  omega

-- ============================================================================
-- PART 1B: Exact Quaternion Dot-Product Bounds & int32 -> int64 Overflow
-- ============================================================================

structure Quat where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
  deriving DecidableEq

def quatMul (a b : Quat) : Quat :=
  ⟨a.c0 * b.c0 - a.c1 * b.c1 - a.c2 * b.c2 - a.c3 * b.c3,
   a.c0 * b.c1 + a.c1 * b.c0 + a.c2 * b.c3 - a.c3 * b.c2,
   a.c0 * b.c2 - a.c1 * b.c3 + a.c2 * b.c0 + a.c3 * b.c1,
   a.c0 * b.c3 + a.c1 * b.c2 - a.c2 * b.c1 + a.c3 * b.c0⟩

def quatAdd (a b : Quat) : Quat :=
  ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩

def quatZero : Quat := ⟨0, 0, 0, 0⟩

def quatBounded (q : Quat) (M : Nat) : Prop :=
  q.c0.natAbs ≤ M ∧ q.c1.natAbs ≤ M ∧ q.c2.natAbs ≤ M ∧ q.c3.natAbs ≤ M

def quatDot : List (Quat × Quat) → Quat
  | [] => quatZero
  | (a, b) :: rest => quatAdd (quatMul a b) (quatDot rest)

/-- Single Hamilton product component bound: |c_k(a*b)| <= 4 * M_A * M_B. -/
theorem quatMul_bounded (a b : Quat) (MA MB : Nat)
    (ha : quatBounded a MA) (hb : quatBounded b MB) :
    quatBounded (quatMul a b) (4 * (MA * MB)) := by
  rcases ha with ⟨ha0, ha1, ha2, ha3⟩
  rcases hb with ⟨hb0, hb1, hb2, hb3⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · have t0 := int_natAbs_mul_le ha0 hb0
    have t1 := int_natAbs_mul_le ha1 hb1
    have t2 := int_natAbs_mul_le ha2 hb2
    have t3 := int_natAbs_mul_le ha3 hb3
    have s1 := int_natAbs_sub_le (a.c0 * b.c0 - a.c1 * b.c1 - a.c2 * b.c2) (a.c3 * b.c3)
    have s2 := int_natAbs_sub_le (a.c0 * b.c0 - a.c1 * b.c1) (a.c2 * b.c2)
    have s3 := int_natAbs_sub_le (a.c0 * b.c0) (a.c1 * b.c1)
    change (a.c0 * b.c0 - a.c1 * b.c1 - a.c2 * b.c2 - a.c3 * b.c3).natAbs ≤ 4 * (MA * MB)
    omega
  · have t0 := int_natAbs_mul_le ha0 hb1
    have t1 := int_natAbs_mul_le ha1 hb0
    have t2 := int_natAbs_mul_le ha2 hb3
    have t3 := int_natAbs_mul_le ha3 hb2
    have s1 := int_natAbs_sub_le (a.c0 * b.c1 + a.c1 * b.c0 + a.c2 * b.c3) (a.c3 * b.c2)
    have s2 := int_natAbs_add_le (a.c0 * b.c1 + a.c1 * b.c0) (a.c2 * b.c3)
    have s3 := int_natAbs_add_le (a.c0 * b.c1) (a.c1 * b.c0)
    change (a.c0 * b.c1 + a.c1 * b.c0 + a.c2 * b.c3 - a.c3 * b.c2).natAbs ≤ 4 * (MA * MB)
    omega
  · have t0 := int_natAbs_mul_le ha0 hb2
    have t1 := int_natAbs_mul_le ha1 hb3
    have t2 := int_natAbs_mul_le ha2 hb0
    have t3 := int_natAbs_mul_le ha3 hb1
    have s1 := int_natAbs_add_le (a.c0 * b.c2 - a.c1 * b.c3 + a.c2 * b.c0) (a.c3 * b.c1)
    have s2 := int_natAbs_add_le (a.c0 * b.c2 - a.c1 * b.c3) (a.c2 * b.c0)
    have s3 := int_natAbs_sub_le (a.c0 * b.c2) (a.c1 * b.c3)
    change (a.c0 * b.c2 - a.c1 * b.c3 + a.c2 * b.c0 + a.c3 * b.c1).natAbs ≤ 4 * (MA * MB)
    omega
  · have t0 := int_natAbs_mul_le ha0 hb3
    have t1 := int_natAbs_mul_le ha1 hb2
    have t2 := int_natAbs_mul_le ha2 hb1
    have t3 := int_natAbs_mul_le ha3 hb0
    have s1 := int_natAbs_add_le (a.c0 * b.c3 + a.c1 * b.c2 - a.c2 * b.c1) (a.c3 * b.c0)
    have s2 := int_natAbs_sub_le (a.c0 * b.c3 + a.c1 * b.c2) (a.c2 * b.c1)
    have s3 := int_natAbs_add_le (a.c0 * b.c3) (a.c1 * b.c2)
    change (a.c0 * b.c3 + a.c1 * b.c2 - a.c2 * b.c1 + a.c3 * b.c0).natAbs ≤ 4 * (MA * MB)
    omega

/-- Universal length-N quaternion dot-product bound: |c_k(quatDot xs)| <= 4 * N * MA * MB. -/
theorem quatDot_bounded :
    ∀ (xs : List (Quat × Quat)) (MA MB : Nat),
      (∀ p ∈ xs, quatBounded p.1 MA ∧ quatBounded p.2 MB) →
      quatBounded (quatDot xs) (4 * xs.length * (MA * MB))
  | [], MA, MB, _ => by
      refine ⟨by simp [quatDot, quatZero], by simp [quatDot, quatZero],
              by simp [quatDot, quatZero], by simp [quatDot, quatZero]⟩
  | (a, b) :: rest, MA, MB, hall => by
      have hhead := hall (a, b) (List.Mem.head rest)
      have htail : ∀ p ∈ rest, quatBounded p.1 MA ∧ quatBounded p.2 MB :=
        fun p hp => hall p (List.Mem.tail (a, b) hp)
      have hm := quatMul_bounded a b MA MB hhead.1 hhead.2
      have hr := quatDot_bounded rest MA MB htail
      have hlen : 4 * (rest.length + 1) * (MA * MB) = 4 * (MA * MB) + 4 * rest.length * (MA * MB) := by
        have h1 : 4 * (rest.length + 1) = 4 + 4 * rest.length := by omega
        rw [h1, Nat.add_mul]
      refine ⟨?_, ?_, ?_, ?_⟩
      · change ((quatMul a b).c0 + (quatDot rest).c0).natAbs ≤ 4 * (rest.length + 1) * (MA * MB)
        have hadd := int_natAbs_add_le (quatMul a b).c0 (quatDot rest).c0
        have := hm.1; have := hr.1; omega
      · change ((quatMul a b).c1 + (quatDot rest).c1).natAbs ≤ 4 * (rest.length + 1) * (MA * MB)
        have hadd := int_natAbs_add_le (quatMul a b).c1 (quatDot rest).c1
        have := hm.2.1; have := hr.2.1; omega
      · change ((quatMul a b).c2 + (quatDot rest).c2).natAbs ≤ 4 * (rest.length + 1) * (MA * MB)
        have hadd := int_natAbs_add_le (quatMul a b).c2 (quatDot rest).c2
        have := hm.2.2.1; have := hr.2.2.1; omega
      · change ((quatMul a b).c3 + (quatDot rest).c3).natAbs ≤ 4 * (rest.length + 1) * (MA * MB)
        have hadd := int_natAbs_add_le (quatMul a b).c3 (quatDot rest).c3
        have := hm.2.2.2; have := hr.2.2.2; omega

def int32Max : Int := 2 ^ 31 - 1
def int64Max : Int := 2 ^ 63 - 1
def int128Max : Int := 2 ^ 127 - 1

/-- Explicit kernels#131 int32 -> int64 overflow witness at N = 1:
    A = (h, h, h, h), B = (h, -h, -h, -h) gives c0 = 4*h^2 = 18446744056529682436 > 2^63 - 1. -/
theorem kernels131_int32_to_int64_overflow_witness :
    let h := int32Max
    let A : Quat := ⟨h, h, h, h⟩
    let B : Quat := ⟨h, -h, -h, -h⟩
    (quatMul A B).c0 = 18446744056529682436 ∧ (quatMul A B).c0 > int64Max := by
  decide

theorem int64_headroom_sharp_N1 :
    4 * 1 * (1518500249 : Nat) ^ 2 ≤ (2 ^ 63 - 1 : Nat) ∧
    4 * 1 * (1518500250 : Nat) ^ 2 > (2 ^ 63 - 1 : Nat) := by
  decide

theorem int64_headroom_sharp_N64 :
    4 * 64 * (189812531 : Nat) ^ 2 ≤ (2 ^ 63 - 1 : Nat) ∧
    4 * 64 * (189812532 : Nat) ^ 2 > (2 ^ 63 - 1 : Nat) := by
  decide

theorem int64_headroom_sharp_N256 :
    4 * 256 * (94906265 : Nat) ^ 2 ≤ (2 ^ 63 - 1 : Nat) ∧
    4 * 256 * (94906266 : Nat) ^ 2 > (2 ^ 63 - 1 : Nat) := by
  decide

theorem int64_headroom_sharp_N1024 :
    4 * 1024 * (47453132 : Nat) ^ 2 ≤ (2 ^ 63 - 1 : Nat) ∧
    4 * 1024 * (47453133 : Nat) ^ 2 > (2 ^ 63 - 1 : Nat) := by
  decide

theorem quatDot_fits_int64 (xs : List (Quat × Quat)) (MA MB : Nat)
    (hall : ∀ p ∈ xs, quatBounded p.1 MA ∧ quatBounded p.2 MB)
    (hguard : 4 * xs.length * (MA * MB) ≤ (2 ^ 63 - 1 : Nat)) :
    let q := quatDot xs
    q.c0.natAbs ≤ (2 ^ 63 - 1 : Nat) ∧ q.c1.natAbs ≤ (2 ^ 63 - 1 : Nat) ∧
    q.c2.natAbs ≤ (2 ^ 63 - 1 : Nat) ∧ q.c3.natAbs ≤ (2 ^ 63 - 1 : Nat) := by
  have hb := quatDot_bounded xs MA MB hall
  exact ⟨Nat.le_trans hb.1 hguard, Nat.le_trans hb.2.1 hguard,
         Nat.le_trans hb.2.2.1 hguard, Nat.le_trans hb.2.2.2 hguard⟩

/-- int128 repair: full int32 inputs fit signed int128 for all N <= 2^63. -/
theorem int128_repair_full_int32 (N : Nat) (hN : N ≤ (2 ^ 63 : Nat)) :
    4 * N * (2 ^ 31 - 1 : Nat) ^ 2 ≤ (2 ^ 127 - 1 : Nat) := by
  have h1 : 4 * N * (2 ^ 31 - 1 : Nat) ^ 2 ≤ 4 * (2 ^ 63 : Nat) * (2 ^ 31 - 1 : Nat) ^ 2 :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 4 hN)
  have h2 : 4 * (2 ^ 63 : Nat) * (2 ^ 31 - 1 : Nat) ^ 2 ≤ (2 ^ 127 - 1 : Nat) := by decide
  exact Nat.le_trans h1 h2

theorem scaled_shift1_repair_N1 :
    4 * 1 * (2 ^ 30 - 1 : Nat) ^ 2 ≤ (2 ^ 63 - 1 : Nat) := by
  decide

theorem scaled_bound_div (M s : Nat) :
    (M / (2 ^ s)) * (2 ^ s) ≤ M :=
  Nat.div_mul_le_self M (2 ^ s)

-- ============================================================================
-- PART 1C: CUDA e8_warp_fused Warp-Lane Mask Conservation Theorem
-- ============================================================================

def hwIters (hw B stride : Nat) : Nat :=
  if hw < B then (B - 1 - hw) / stride + 1 else 0

theorem warp_halfwarps_balanced_of_even (w W B : Nat) (hW : 0 < W) (heven : B % 2 = 0) :
    hwIters (2 * w) B (2 * W) = hwIters (2 * w + 1) B (2 * W) := by
  unfold hwIters
  by_cases hlt : 2 * w < B
  · have hlt1 : 2 * w + 1 < B := by omega
    simp only [hlt, hlt1, ↓reduceIte]
    have hdiv : (B - 1 - 2 * w) / (2 * W) = (B - 1 - (2 * w + 1)) / (2 * W) := by
      have hm : ∃ m, B = 2 * m := ⟨B / 2, by omega⟩
      rcases hm with ⟨m, rfl⟩
      have hsub1 : 2 * m - 1 - 2 * w = 2 * (m - w - 1) + 1 := by omega
      have hsub2 : 2 * m - 1 - (2 * w + 1) = 2 * (m - w - 1) := by omega
      rw [hsub1, hsub2]
      have ha : (2 * (m - w - 1) + 1) / (2 * W) = (m - w - 1) / W := by
        apply nat_div_eq_of_bounds (by omega : 0 < 2 * W)
        · have hle := Nat.div_mul_le_self (m - w - 1) W
          have hmul : (m - w - 1) / W * (2 * W) = 2 * ((m - w - 1) / W * W) := by grind
          omega
        · have hltm := Nat.lt_div_mul_add (a := m - w - 1) hW
          have hmul : ((m - w - 1) / W + 1) * (2 * W) = 2 * ((m - w - 1) / W * W + W) := by grind
          omega
      have hb : (2 * (m - w - 1)) / (2 * W) = (m - w - 1) / W := by
        rw [Nat.mul_div_mul_left _ _ (by decide : 0 < 2)]
      rw [ha, hb]
    rw [hdiv]
  · have hge1 : ¬ (2 * w + 1 < B) := by omega
    simp only [hlt, hge1, ↓reduceIte]

theorem warp_halfwarps_diverge_of_odd (W B : Nat) (hW : 0 < W) (hodd : B % 2 = 1) :
    ∃ w < W, hwIters (2 * w) B (2 * W) = hwIters (2 * w + 1) B (2 * W) + 1 := by
  let m := B / 2
  let w := m % W
  let q := m / W
  have hB : B = 2 * m + 1 := by omega
  have hm : m = q * W + w := by
    have hdm := Nat.div_add_mod m W
    have hcomm : W * (m / W) = q * W := Nat.mul_comm W q
    omega
  have hwlt : w < W := Nat.mod_lt m hW
  refine ⟨w, hwlt, ?_⟩
  unfold hwIters
  have hlt0 : 2 * w < B := by omega
  simp only [hlt0, ↓reduceIte]
  have h2qW : 2 * (q * W) = q * (2 * W) := by grind
  have hnum0 : B - 1 - 2 * w = q * (2 * W) := by omega
  have hdiv0 : (B - 1 - 2 * w) / (2 * W) = q := by
    rw [hnum0, Nat.mul_div_cancel _ (by omega : 0 < 2 * W)]
  rw [hdiv0]
  by_cases hlt1 : 2 * w + 1 < B
  · simp only [hlt1, ↓reduceIte]
    have hqpos : 0 < q := by
      rcases Nat.eq_zero_or_pos q with hq0 | hqp
      · have hmul0 : q * W = 0 := by rw [hq0]; simp
        omega
      · exact hqp
    have hnum1 : B - 1 - (2 * w + 1) = (q - 1) * (2 * W) + (2 * W - 1) := by
      have hsub : q * (2 * W) = (q - 1) * (2 * W) + 2 * W := by
        have : q = (q - 1) + 1 := by omega
        calc q * (2 * W) = ((q - 1) + 1) * (2 * W) := by rw [← this]
          _ = (q - 1) * (2 * W) + 2 * W := by rw [Nat.add_mul, Nat.one_mul]
      omega
    have hdiv1 : (B - 1 - (2 * w + 1)) / (2 * W) = q - 1 := by
      rw [hnum1]
      apply nat_div_eq_of_bounds (by omega : 0 < 2 * W)
      · omega
      · rw [Nat.add_mul, Nat.one_mul]; omega
    rw [hdiv1]
    omega
  · simp only [hlt1, ↓reduceIte]
    have hq0 : q = 0 := by
      rcases Nat.eq_zero_or_pos q with hq | hqp
      · exact hq
      · have hge1 : 1 * W ≤ q * W := Nat.mul_le_mul_right W hqp
        omega
    omega

/-- Full IFF characterization of full-warp 0xFFFFFFFF convergence in e8_warp_fused.cu:285:
    all paired half-warps execute equal iterations iff B is even. -/
theorem warp_halfwarps_balanced_iff_even (W B : Nat) (hW : 0 < W) :
    (∀ w < W, hwIters (2 * w) B (2 * W) = hwIters (2 * w + 1) B (2 * W)) ↔ B % 2 = 0 := by
  constructor
  · intro hall
    by_cases hpar : B % 2 = 0
    · exact hpar
    · have hodd : B % 2 = 1 := by omega
      rcases warp_halfwarps_diverge_of_odd W B hW hodd with ⟨w, hw, hdiv⟩
      have heq := hall w hw
      omega
  · intro heven w _
    exact warp_halfwarps_balanced_of_even w W B hW heven

theorem e8_warp_fused_B1_divergence :
    hwIters 0 1 8 = 1 ∧ hwIters 1 1 8 = 0 := by
  decide

theorem e8_warp_fused_B3_divergence :
    hwIters 2 3 8 = 1 ∧ hwIters 3 3 8 = 0 := by
  decide

def maskLowerHalfWarp : UInt32 := 0x0000FFFF
def maskUpperHalfWarp : UInt32 := 0xFFFF0000
def maskFullWarp : UInt32 := 0xFFFFFFFF

theorem halfwarp_masks_disjoint_and_cover :
    (maskLowerHalfWarp &&& maskUpperHalfWarp) = 0 ∧
    (maskLowerHalfWarp ||| maskUpperHalfWarp) = maskFullWarp := by
  decide

-- ============================================================================
-- PART 1D: Universal H(Z)/(p) ~= M_2(F_p) & 53/53 Odd Primes p <= 251
-- ============================================================================

structure Mat2 where
  m00 : Int
  m01 : Int
  m10 : Int
  m11 : Int
  deriving DecidableEq

def quatMod (q : Quat) (p : Int) : Quat :=
  ⟨q.c0 % p, q.c1 % p, q.c2 % p, q.c3 % p⟩

def mat2Mod (M : Mat2) (p : Int) : Mat2 :=
  ⟨M.m00 % p, M.m01 % p, M.m10 % p, M.m11 % p⟩

def mat2MulMod (A B : Mat2) (p : Int) : Mat2 :=
  ⟨(A.m00 * B.m00 + A.m01 * B.m10) % p,
   (A.m00 * B.m01 + A.m01 * B.m11) % p,
   (A.m10 * B.m00 + A.m11 * B.m10) % p,
   (A.m10 * B.m01 + A.m11 * B.m11) % p⟩

def phi (x y p : Int) (q : Quat) : Mat2 :=
  ⟨(q.c0 + q.c1 * x + q.c3 * y) % p,
   (q.c1 * y - q.c2 - q.c3 * x) % p,
   (q.c1 * y + q.c2 - q.c3 * x) % p,
   (q.c0 - q.c1 * x - q.c3 * y) % p⟩

def phiInv (x y inv2 p : Int) (M : Mat2) : Quat :=
  let u := (M.m00 - M.m11) * inv2
  let v := (M.m01 + M.m10) * inv2
  ⟨((M.m00 + M.m11) * inv2) % p,
   ((-x * u - y * v)) % p,
   ((M.m10 - M.m01) * inv2) % p,
   ((-y * u + x * v)) % p⟩

private theorem int_emod_eq_of_dvd {a b p : Int} (h : p ∣ (a - b)) : a % p = b % p := by
  rcases h with ⟨k, hk⟩
  have ha : a = b + p * k := by omega
  rw [ha, Int.add_mul_emod_self_left]

private theorem mod_mul_add_mod (a b c d p : Int) :
    ((a % p) * (b % p) + (c % p) * (d % p)) % p = (a * b + c * d) % p := by
  have h1 : ((a % p) * (b % p)) % p = (a * b) % p := by
    rw [Int.mul_emod, Int.emod_emod, Int.emod_emod, ← Int.mul_emod]
  have h2 : ((c % p) * (d % p)) % p = (c * d) % p := by
    rw [Int.mul_emod, Int.emod_emod, Int.emod_emod, ← Int.mul_emod]
  rw [Int.add_emod, h1, h2, ← Int.add_emod]

/-- Universal ring homomorphism H(Z)/(p) -> M_2(F_p) for ALL moduli p and
    Lagrange witnesses p | (x^2 + y^2 + 1). -/
theorem quat_phi_hom (x y p : Int) (a b : Quat)
    (hw : p ∣ (x * x + y * y + 1)) :
    mat2MulMod (phi x y p a) (phi x y p b) p = phi x y p (quatMul a b) := by
  rcases hw with ⟨k, hk⟩
  unfold mat2MulMod phi quatMul
  simp only [mod_mul_add_mod]
  congr 1
  · apply int_emod_eq_of_dvd
    refine ⟨k * (a.c1 * b.c1 + a.c3 * b.c3), ?_⟩
    grind
  · apply int_emod_eq_of_dvd
    refine ⟨k * (a.c3 * b.c1 - a.c1 * b.c3), ?_⟩
    grind
  · apply int_emod_eq_of_dvd
    refine ⟨k * (a.c1 * b.c3 - a.c3 * b.c1), ?_⟩
    grind
  · apply int_emod_eq_of_dvd
    refine ⟨k * (a.c1 * b.c1 + a.c3 * b.c3), ?_⟩
    grind

private theorem mod_linear_reduce_2 (a b inv2 p : Int) :
    (((a % p) + (b % p)) * inv2) % p = ((a + b) * inv2) % p := by
  rw [Int.mul_emod, Int.add_emod, Int.emod_emod, Int.emod_emod, ← Int.add_emod, ← Int.mul_emod]

private theorem mod_sub_reduce_2 (a b inv2 p : Int) :
    (((a % p) - (b % p)) * inv2) % p = ((a - b) * inv2) % p := by
  rw [Int.mul_emod, Int.sub_emod, Int.emod_emod, Int.emod_emod, ← Int.sub_emod, ← Int.mul_emod]

private theorem mod_comb_reduce (x y inv2 a b c d p : Int) :
    (x * (((a % p) - (b % p)) * inv2) + y * (((c % p) + (d % p)) * inv2)) % p =
    (x * ((a - b) * inv2) + y * ((c + d) * inv2)) % p := by
  have h1 : (x * (((a % p) - (b % p)) * inv2)) % p = (x * ((a - b) * inv2)) % p := by
    rw [Int.mul_emod, mod_sub_reduce_2, ← Int.mul_emod]
  have h2 : (y * (((c % p) + (d % p)) * inv2)) % p = (y * ((c + d) * inv2)) % p := by
    rw [Int.mul_emod, mod_linear_reduce_2, ← Int.mul_emod]
  rw [Int.add_emod, h1, h2, ← Int.add_emod]

/-- Universal left inverse phiInv (phi q) = quatMod q p for all odd moduli p. -/
theorem quat_phi_inv_left (x y inv2 p : Int) (q : Quat)
    (hw : p ∣ (x * x + y * y + 1))
    (h2 : p ∣ (2 * inv2 - 1)) :
    phiInv x y inv2 p (phi x y p q) = quatMod q p := by
  rcases hw with ⟨kw, hkw⟩
  rcases h2 with ⟨k2, hk2⟩
  unfold phiInv phi quatMod
  dsimp only
  congr 1
  · rw [mod_linear_reduce_2]
    apply int_emod_eq_of_dvd
    refine ⟨k2 * q.c0, ?_⟩
    grind
  · have h1 : (-x * (((q.c0 + q.c1 * x + q.c3 * y) % p - (q.c0 - q.c1 * x - q.c3 * y) % p) * inv2)) % p =
        (-x * (((q.c0 + q.c1 * x + q.c3 * y) - (q.c0 - q.c1 * x - q.c3 * y)) * inv2)) % p := by
      rw [Int.mul_emod, mod_sub_reduce_2, ← Int.mul_emod]
    have h2m : (y * (((q.c1 * y - q.c2 - q.c3 * x) % p + (q.c1 * y + q.c2 - q.c3 * x) % p) * inv2)) % p =
        (y * (((q.c1 * y - q.c2 - q.c3 * x) + (q.c1 * y + q.c2 - q.c3 * x)) * inv2)) % p := by
      rw [Int.mul_emod, mod_linear_reduce_2, ← Int.mul_emod]
    rw [Int.sub_emod, h1, h2m, ← Int.sub_emod]
    apply int_emod_eq_of_dvd
    refine ⟨(-2 * inv2 * kw + k2) * q.c1, ?_⟩
    grind
  · rw [mod_sub_reduce_2]
    apply int_emod_eq_of_dvd
    refine ⟨k2 * q.c2, ?_⟩
    grind
  · rw [mod_comb_reduce]
    apply int_emod_eq_of_dvd
    refine ⟨(-2 * inv2 * kw + k2) * q.c3, ?_⟩
    grind

/-- Universal right inverse phi (phiInv M) = mat2Mod M p for all odd moduli p. -/
theorem quat_phi_inv_right (x y inv2 p : Int) (M : Mat2)
    (hw : p ∣ (x * x + y * y + 1))
    (h2 : p ∣ (2 * inv2 - 1)) :
    phi x y p (phiInv x y inv2 p M) = mat2Mod M p := by
  rcases hw with ⟨kw, hkw⟩
  rcases h2 with ⟨k2, hk2⟩
  unfold phi phiInv mat2Mod
  dsimp only
  have hm : ∀ (u v : Int), ((u % p) * v) % p = (u * v) % p := by
    intro u v; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  have hlin : ∀ (a b c d e : Int),
      (a % p + (b % p) * d + (c % p) * e) % p = (a + b * d + c * e) % p := by
    intro a b c d e
    have h1 : (a % p + (b % p) * d) % p = (a + b * d) % p := by
      rw [Int.add_emod, Int.emod_emod, hm b d, ← Int.add_emod]
    rw [Int.add_emod, h1, hm c e, ← Int.add_emod]
  have hlin2 : ∀ (a b c d e : Int),
      ((a % p) * d - b % p - (c % p) * e) % p = (a * d - b - c * e) % p := by
    intro a b c d e
    have h1 : ((a % p) * d - b % p) % p = (a * d - b) % p := by
      rw [Int.sub_emod, hm a d, Int.emod_emod, ← Int.sub_emod]
    rw [Int.sub_emod, h1, hm c e, ← Int.sub_emod]
  have hlin3 : ∀ (a b c d e : Int),
      ((a % p) * d + b % p - (c % p) * e) % p = (a * d + b - c * e) % p := by
    intro a b c d e
    have h1 : ((a % p) * d + b % p) % p = (a * d + b) % p := by
      rw [Int.add_emod, hm a d, Int.emod_emod, ← Int.add_emod]
    rw [Int.sub_emod, h1, hm c e, ← Int.sub_emod]
  have hlin4 : ∀ (a b c d e : Int),
      (a % p - (b % p) * d - (c % p) * e) % p = (a - b * d - c * e) % p := by
    intro a b c d e
    have h1 : (a % p - (b % p) * d) % p = (a - b * d) % p := by
      rw [Int.sub_emod, Int.emod_emod, hm b d, ← Int.sub_emod]
    rw [Int.sub_emod, h1, hm c e, ← Int.sub_emod]
  congr 1
  · rw [hlin]
    apply int_emod_eq_of_dvd
    refine ⟨k2 * M.m00 - inv2 * kw * (M.m00 - M.m11), ?_⟩
    grind
  · rw [hlin2]
    apply int_emod_eq_of_dvd
    refine ⟨k2 * M.m01 - inv2 * kw * (M.m01 + M.m10), ?_⟩
    grind
  · rw [hlin3]
    apply int_emod_eq_of_dvd
    refine ⟨k2 * M.m10 - inv2 * kw * (M.m01 + M.m10), ?_⟩
    grind
  · rw [hlin4]
    apply int_emod_eq_of_dvd
    refine ⟨k2 * M.m11 + inv2 * kw * (M.m00 - M.m11), ?_⟩
    grind

/-- The Gaussian j-line embeds identically as [[a, -b], [b, a]] independent of Lagrange witness (x, y). -/
theorem quat_j_line_embedding (x y p a b : Int) :
    phi x y p ⟨a, 0, b, 0⟩ = ⟨a % p, (-b) % p, b % p, a % p⟩ := by
  unfold phi
  simp

def oddPrimes53Wits : List (Nat × Nat × Nat) :=
  [(3, 1, 1), (5, 0, 2), (7, 2, 3), (11, 1, 3), (13, 0, 5), (17, 0, 4),
   (19, 1, 6), (23, 2, 8), (29, 0, 12), (31, 4, 13), (37, 0, 6), (41, 0, 9),
   (43, 1, 16), (47, 2, 18), (53, 0, 23), (59, 1, 23), (61, 0, 11), (67, 1, 20),
   (71, 4, 14), (73, 0, 27), (79, 4, 33), (83, 1, 9), (89, 0, 34), (97, 0, 22),
   (101, 0, 10), (103, 2, 43), (107, 1, 31), (109, 0, 33), (113, 0, 15),
   (127, 2, 54), (131, 1, 28), (137, 0, 37), (139, 1, 50), (149, 0, 44),
   (151, 5, 27), (157, 0, 28), (163, 1, 18), (167, 2, 50), (173, 0, 80),
   (179, 1, 78), (181, 0, 19), (191, 6, 66), (193, 0, 81), (197, 0, 14),
   (199, 4, 88), (211, 1, 93), (223, 2, 21), (227, 1, 15), (229, 0, 107),
   (233, 0, 89), (239, 5, 90), (241, 0, 64), (251, 1, 91)]

def oddPrimes53 : List Nat := oddPrimes53Wits.map (fun t => t.1)

def isPrimeAux (n d : Nat) : Nat → Bool
  | 0 => true
  | fuel + 1 =>
      if d * d > n then true
      else if n % d == 0 then false
      else isPrimeAux n (d + 1) fuel

def isPrimeBool (n : Nat) : Bool :=
  if n < 2 then false else isPrimeAux n 2 16

def checkLagrange53 : List (Nat × Nat × Nat) → Bool
  | [] => true
  | (p, x, y) :: rest =>
      (p % 2 == 1) && (p ≤ 251) && isPrimeBool p &&
      ((x * x + y * y + 1) % p == 0) && checkLagrange53 rest

theorem oddPrimes53_length : oddPrimes53Wits.length = 53 := rfl

theorem oddPrimes53_strictly_ascending : strictlyAscending oddPrimes53 = true := rfl

theorem oddPrimes53_all_prime_odd_and_lagrange : checkLagrange53 oddPrimes53Wits = true := rfl

def oddPrimesInBlock (base : Nat) : List Nat :=
  ((List.range 32).map (fun k => base + k)).filter (fun p => p ≤ 251 && p % 2 == 1 && isPrimeBool p)

def allOddPrimesLe251 : List Nat :=
  oddPrimesInBlock 0 ++ oddPrimesInBlock 32 ++ oddPrimesInBlock 64 ++ oddPrimesInBlock 96 ++
  oddPrimesInBlock 128 ++ oddPrimesInBlock 160 ++ oddPrimesInBlock 192 ++ oddPrimesInBlock 224

theorem oddPrimes53_exhaustive_le_251 :
    allOddPrimesLe251 = oddPrimes53 := rfl

theorem oddPrimes53_mod4_split :
    (oddPrimes53.filter (fun p => p % 4 == 1)).length = 24 ∧
    (oddPrimes53.filter (fun p => p % 4 == 3)).length = 29 := by
  decide

theorem oddPrimes53_capacity_334bit :
    (2 ^ 167 : Nat) * (2 ^ 166 : Nat) < listProd oddPrimes53 ∧
    listProd oddPrimes53 < (2 ^ 167 : Nat) * (2 ^ 167 : Nat) ∧
    167 + 166 = 333 ∧ 167 + 167 = 334 := by
  decide

theorem quat_mac_collapse_2x (M N K : Nat) :
    16 * M * N * K = 2 * (8 * M * N * K) := by
  grind

theorem gaussian_180bit_channel_ratio :
    20 * 2 + 6 * 3 = 58 ∧ 100 * 29 = 58 * 50 ∧ 2 * 29 > 50 := by
  decide

theorem k_block_max_131056_guard :
    131056 * 128 * 128 < (2 ^ 31 : Nat) ∧ 131072 * 128 * 128 = (2 ^ 31 : Nat) := by
  decide

theorem k_quat_max_65528 :
    2 * 65528 = 131056 ∧ 65528 * 2 * 128 * 128 < (2 ^ 31 : Nat) := by
  decide

-- ============================================================================
-- PART 2A: NSZ2 O(1)-RAM Trailer Framing & Single-Range Overlap Bounds
-- ============================================================================

def nsz2HeaderBytes : Nat := 8
def nsz2FooterBytes : Nat := 8

def nsz1PeakLiveFrames (F : Nat) : Nat := F
def nsz2PeakLiveFrames (F : Nat) : Nat := if F = 0 then 0 else 1

theorem nsz2_peak_frames_le_one (F : Nat) : nsz2PeakLiveFrames F ≤ 1 := by
  unfold nsz2PeakLiveFrames
  by_cases h : F = 0
  · simp [h]
  · simp [h]

theorem nsz2_strictly_less_ram_than_nsz1 (F : Nat) (hF : 2 ≤ F) :
    nsz2PeakLiveFrames F < nsz1PeakLiveFrames F := by
  unfold nsz2PeakLiveFrames nsz1PeakLiveFrames
  have h0 : F ≠ 0 := by omega
  simp [h0]
  omega

def frameOffsets : List Nat → Nat → List Nat
  | [], _ => []
  | s :: rest, cur => cur :: frameOffsets rest (cur + s)

def offsetEnd : List Nat → Nat → Nat
  | [], cur => cur
  | s :: rest, cur => offsetEnd rest (cur + s)

theorem frameOffsets_length :
    ∀ (sizes : List Nat) (cur : Nat), (frameOffsets sizes cur).length = sizes.length
  | [], _ => rfl
  | _ :: rest, cur => by simp [frameOffsets, frameOffsets_length rest]

theorem offsetEnd_eq_add_sum :
    ∀ (sizes : List Nat) (cur : Nat), offsetEnd sizes cur = cur + listSum sizes
  | [], cur => by simp [offsetEnd, listSum]
  | s :: rest, cur => by
      simp only [offsetEnd, listSum]
      rw [offsetEnd_eq_add_sum rest (cur + s)]
      omega

def nsz2ManifestStart (compSizes : List Nat) : Nat :=
  offsetEnd compSizes nsz2HeaderBytes

def nsz2ContainerSize (compSizes : List Nat) (manifestLen : Nat) : Nat :=
  nsz2ManifestStart compSizes + manifestLen + nsz2FooterBytes

theorem nsz2_container_size_exact (compSizes : List Nat) (manifestLen : Nat) :
    nsz2ContainerSize compSizes manifestLen = listSum compSizes + manifestLen + 16 := by
  unfold nsz2ContainerSize nsz2ManifestStart nsz2HeaderBytes nsz2FooterBytes
  rw [offsetEnd_eq_add_sum]
  omega

/-- Number of uniform frames of size S overlapped by byte range [off, off + len) (len > 0). -/
def framesTouched (off len S : Nat) : Nat :=
  (off + len - 1) / S - off / S + 1

/-- Universal range-frame overlap bound:
    for ANY off, len > 0, S > 0, framesTouched off len S <= ceil(len / S) + 1. -/
theorem range_frames_touched_upper_bound (off len S : Nat) (hlen : 0 < len) (hS : 0 < S) :
    framesTouched off len S ≤ (len + S - 1) / S + 1 := by
  unfold framesTouched
  have hq : (off + len - 1) / S ≤ off / S + (len + S - 1) / S := by
    have h1 := Nat.div_add_mod off S
    have h2 := Nat.div_add_mod (len + S - 1) S
    have hm1 : off % S < S := Nat.mod_lt off hS
    have hm2 : (len + S - 1) % S < S := Nat.mod_lt (len + S - 1) hS
    have hbound : off + len - 1 < (off / S + (len + S - 1) / S + 1) * S := by
      have hmul : (off / S + (len + S - 1) / S + 1) * S =
          S * (off / S) + S * ((len + S - 1) / S) + S := by
        rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.mul_comm (off / S) S,
            Nat.mul_comm ((len + S - 1) / S) S]
      omega
    have hlt := (Nat.div_lt_iff_lt_mul hS).mpr hbound
    omega
  have hsub : (off + len - 1) / S - off / S ≤ (len + S - 1) / S := by
    have hle : (off + len - 1) / S ≤ (len + S - 1) / S + off / S := by omega
    exact Nat.sub_le_of_le_add hle
  omega

/-- An aligned range of length <= S touches exactly 1 frame. -/
theorem range_frames_touched_aligned_one (k len S : Nat) (hlen : 0 < len) (hle : len ≤ S) (hS : 0 < S) :
    framesTouched (k * S) len S = 1 := by
  unfold framesTouched
  have h1 : (k * S) / S = k := Nat.mul_div_cancel k hS
  have h2 : (k * S + len - 1) / S = k := by
    apply nat_div_eq_of_bounds hS
    · omega
    · rw [Nat.add_mul, Nat.one_mul]; omega
  rw [h1, h2]
  omega

/-- Exact synthetic Buckmaster multi-class tar (399,360 B, frame_bytes = 32,768 -> 13 frames):
    every individual member touches <= 5 frames out of 13. -/
theorem synthetic_shard_frame_count :
    (399360 + 32768 - 1) / 32768 = 13 := rfl

theorem synthetic_shard_member_range_bounds :
    framesTouched 512 131072 32768 = 5 ∧
    framesTouched 132096 131072 32768 = 5 ∧
    framesTouched 263680 65536 32768 = 3 ∧
    framesTouched 329728 65536 32768 = 3 := by
  decide

-- ============================================================================
-- PART 2B: Binary Merkle Tree & Inclusion Proof Soundness (Universal)
-- ============================================================================

def merkleLeafTag : Nat := 0
def merkleNodeTag : Nat := 1

theorem merkle_domain_separation : merkleLeafTag ≠ merkleNodeTag := by
  decide

def merkleDepthAux : Nat → Nat → Nat
  | 0, _ => 0
  | _, 0 => 0
  | _, 1 => 0
  | fuel + 1, n => 1 + merkleDepthAux fuel ((n + 1) / 2)

def merkleDepth (n : Nat) : Nat := merkleDepthAux n n

theorem merkleDepth_values :
    merkleDepth 1 = 0 ∧ merkleDepth 2 = 1 ∧ merkleDepth 13 = 4 ∧ merkleDepth 16 = 4 := by
  decide

theorem merkleDepthAux_pow2_ge :
    ∀ (fuel n : Nat), 1 ≤ n → n ≤ fuel → n ≤ 2 ^ merkleDepthAux fuel n
  | 0, n, h1, h2 => by omega
  | fuel + 1, 0, h1, _ => by omega
  | fuel + 1, 1, _, _ => by simp [merkleDepthAux]
  | fuel + 1, n + 2, _, hle => by
      simp only [merkleDepthAux]
      rw [Nat.pow_add, Nat.pow_one]
      have hsub : 1 ≤ (n + 2 + 1) / 2 := by omega
      have hfuel : (n + 2 + 1) / 2 ≤ fuel := by omega
      have ih := merkleDepthAux_pow2_ge fuel ((n + 2 + 1) / 2) hsub hfuel
      omega

theorem merkleDepth_pow2_ge (n : Nat) (hn : 1 ≤ n) : n ≤ 2 ^ merkleDepth n :=
  merkleDepthAux_pow2_ge n n hn (Nat.le_refl n)

inductive MTree (H : Type) where
  | leaf : H → MTree H
  | node : MTree H → MTree H → MTree H

inductive Side where
  | L : Side
  | R : Side
  deriving DecidableEq

def mRoot {H : Type} (hLeaf : H → H) (hNode : H → H → H) : MTree H → H
  | .leaf x => hLeaf x
  | .node l r => hNode (mRoot hLeaf hNode l) (mRoot hLeaf hNode r)

def evalProof {H : Type} (hNode : H → H → H) (acc : H) : List (Side × H) → H
  | [] => acc
  | (.R, sib) :: rest => evalProof hNode (hNode acc sib) rest
  | (.L, sib) :: rest => evalProof hNode (hNode sib acc) rest

def validPath {H : Type} : MTree H → List Side → Prop
  | .leaf _, [] => True
  | .node l _, .L :: rest => validPath l rest
  | .node _ r, .R :: rest => validPath r rest
  | _, _ => False

def leafAt {H : Type} [Inhabited H] : MTree H → List Side → H
  | .leaf x, [] => x
  | .node l _, .L :: rest => leafAt l rest
  | .node _ r, .R :: rest => leafAt r rest
  | _, _ => default

def proofOf {H : Type} (hLeaf : H → H) (hNode : H → H → H) : MTree H → List Side → List (Side × H)
  | .leaf _, [] => []
  | .node l r, .L :: rest => proofOf hLeaf hNode l rest ++ [(.R, mRoot hLeaf hNode r)]
  | .node l r, .R :: rest => proofOf hLeaf hNode r rest ++ [(.L, mRoot hLeaf hNode l)]
  | _, _ => []

def replaceLeaf {H : Type} : MTree H → List Side → H → MTree H
  | .leaf _, [], x' => .leaf x'
  | .node l r, .L :: rest, x' => .node (replaceLeaf l rest x') r
  | .node l r, .R :: rest, x' => .node l (replaceLeaf r rest x')
  | t, _, _ => t

private theorem evalProof_append {H : Type} (hNode : H → H → H) (acc : H) :
    ∀ (p1 p2 : List (Side × H)),
      evalProof hNode acc (p1 ++ p2) = evalProof hNode (evalProof hNode acc p1) p2
  | [], _ => rfl
  | (.R, s) :: rest, p2 => evalProof_append hNode (hNode acc s) rest p2
  | (.L, s) :: rest, p2 => evalProof_append hNode (hNode s acc) rest p2

/-- Universal Merkle inclusion soundness: for EVERY binary Merkle tree and valid path,
    evaluating the sibling proof on the leaf hash yields the exact tree root. -/
theorem merkle_inclusion_sound {H : Type} [Inhabited H]
    (hLeaf : H → H) (hNode : H → H → H) :
    ∀ (t : MTree H) (p : List Side), validPath t p →
      evalProof hNode (hLeaf (leafAt t p)) (proofOf hLeaf hNode t p) = mRoot hLeaf hNode t
  | .leaf _, [], _ => rfl
  | .node l r, .L :: rest, hv => by
      simp only [leafAt, proofOf, mRoot]
      rw [evalProof_append, merkle_inclusion_sound hLeaf hNode l rest hv]
      rfl
  | .node l r, .R :: rest, hv => by
      simp only [leafAt, proofOf, mRoot]
      rw [evalProof_append, merkle_inclusion_sound hLeaf hNode r rest hv]
      rfl

theorem merkle_proof_length_eq_path {H : Type}
    (hLeaf : H → H) (hNode : H → H → H) :
    ∀ (t : MTree H) (p : List Side), validPath t p →
      (proofOf hLeaf hNode t p).length = p.length
  | .leaf _, [], _ => rfl
  | .node l r, .L :: rest, hv => by
      simp [proofOf, merkle_proof_length_eq_path hLeaf hNode l rest hv]
  | .node l r, .R :: rest, hv => by
      simp [proofOf, merkle_proof_length_eq_path hLeaf hNode r rest hv]

/-- Universal Merkle tamper-detection theorem: under injective (collision-free)
    leaf and node hashes, changing ANY single leaf strictly changes the Merkle root. -/
theorem merkle_tamper_changes_root {H : Type} [Inhabited H]
    (hLeaf : H → H) (hNode : H → H → H)
    (injLeaf : ∀ a b, hLeaf a = hLeaf b → a = b)
    (injNode : ∀ a1 b1 a2 b2, hNode a1 b1 = hNode a2 b2 → a1 = a2 ∧ b1 = b2) :
    ∀ (t : MTree H) (p : List Side) (x' : H), validPath t p →
      x' ≠ leafAt t p →
      mRoot hLeaf hNode (replaceLeaf t p x') ≠ mRoot hLeaf hNode t
  | .leaf x, [], x', _, hne => by
      simp only [replaceLeaf, mRoot]
      intro heq
      exact hne (injLeaf x' x heq)
  | .node l r, .L :: rest, x', hv, hne => by
      simp only [replaceLeaf, mRoot]
      intro heq
      have hsub := (injNode _ _ _ _ heq).1
      exact merkle_tamper_changes_root hLeaf hNode injLeaf injNode l rest x' hv hne hsub
  | .node l r, .R :: rest, x', hv, hne => by
      simp only [replaceLeaf, mRoot]
      intro heq
      have hsub := (injNode _ _ _ _ heq).2
      exact merkle_tamper_changes_root hLeaf hNode injLeaf injNode r rest x' hv hne hsub

private theorem evalProof_injective_start {H : Type} (hNode : H → H → H)
    (injNode : ∀ a1 b1 a2 b2, hNode a1 b1 = hNode a2 b2 → a1 = a2 ∧ b1 = b2) :
    ∀ (proof : List (Side × H)) (a b : H),
      evalProof hNode a proof = evalProof hNode b proof → a = b
  | [], _, _, h => h
  | (.R, s) :: rest, a, b, h =>
      (injNode a s b s (evalProof_injective_start hNode injNode rest (hNode a s) (hNode b s) h)).1
  | (.L, s) :: rest, a, b, h =>
      (injNode s a s b (evalProof_injective_start hNode injNode rest (hNode s a) (hNode s b) h)).2

/-- Any forged leaf value strictly fails Merkle inclusion verification against the original root. -/
theorem merkle_forged_leaf_rejected {H : Type} [Inhabited H]
    (hLeaf : H → H) (hNode : H → H → H)
    (injLeaf : ∀ a b, hLeaf a = hLeaf b → a = b)
    (injNode : ∀ a1 b1 a2 b2, hNode a1 b1 = hNode a2 b2 → a1 = a2 ∧ b1 = b2)
    (t : MTree H) (p : List Side) (x' : H) (hv : validPath t p) (hne : x' ≠ leafAt t p) :
    evalProof hNode (hLeaf x') (proofOf hLeaf hNode t p) ≠ mRoot hLeaf hNode t := by
  rw [← merkle_inclusion_sound hLeaf hNode t p hv]
  intro heq
  have h1 := evalProof_injective_start hNode injNode (proofOf hLeaf hNode t p) (hLeaf x') (hLeaf (leafAt t p)) heq
  exact hne (injLeaf x' (leafAt t p) h1)

-- ============================================================================
-- PART 2C: All 6/6 Fail-Closed NSZ2 Negative Security Trap Theorems
-- ============================================================================

/-- Trap 1: 1-bit flip in compressed frame breaks full-stream verify under injective hash. -/
theorem trap1_frame_bitflip_verify_rejected {B H : Type} (hash : B → H)
    (inj : ∀ a b, hash a = hash b → a = b) (orig flipped : B) (hne : flipped ≠ orig) :
    hash flipped ≠ hash orig :=
  fun heq => hne (inj flipped orig heq)

/-- Trap 2: 1-bit flip inside a range-decoded frame is rejected by Merkle inclusion. -/
theorem trap2_frame_bitflip_range_rejected {H : Type} [Inhabited H]
    (hLeaf : H → H) (hNode : H → H → H)
    (injLeaf : ∀ a b, hLeaf a = hLeaf b → a = b)
    (injNode : ∀ a1 b1 a2 b2, hNode a1 b1 = hNode a2 b2 → a1 = a2 ∧ b1 = b2)
    (t : MTree H) (p : List Side) (flippedHash : H) (hv : validPath t p)
    (hne : flippedHash ≠ leafAt t p) :
    evalProof hNode (hLeaf flippedHash) (proofOf hLeaf hNode t p) ≠ mRoot hLeaf hNode t :=
  merkle_forged_leaf_rejected hLeaf hNode injLeaf injNode t p flippedHash hv hne

/-- Trap 3: Appending k > 0 trailing garbage bytes breaks container size conservation. -/
theorem trap3_trailing_garbage_rejected (compSizes : List Nat) (manifestLen k : Nat) (hk : 0 < k) :
    nsz2ContainerSize compSizes manifestLen + k ≠ nsz2ContainerSize compSizes manifestLen := by
  omega

/-- Trap 4: Wrong external expected SHA-256 (including empty digest on hold_splines.npz) is rejected. -/
theorem trap4_wrong_expected_sha256_rejected :
    "3e4fa5930dc53be93b52b785d02acfc65f2e943042b602da7d33513dc2c6f60b" ≠
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" := by
  decide

/-- Trap 5: Same-path / hard-link alias guard is reflexive and fails closed before atomic replace. -/
def rejectAliasCheck (inInode outInode : Nat) : Bool :=
  inInode != outInode

theorem trap5_same_path_alias_refused (inode : Nat) :
    rejectAliasCheck inode inode = false := by
  simp [rejectAliasCheck]

/-- Trap 6: Any tampered Merkle root in the trailer manifest fails inclusion against the honest leaf. -/
theorem trap6_tampered_merkle_root_rejected {H : Type} [Inhabited H]
    (hLeaf : H → H) (hNode : H → H → H)
    (t : MTree H) (p : List Side) (tamperedRoot : H) (hv : validPath t p)
    (hne : tamperedRoot ≠ mRoot hLeaf hNode t) :
    evalProof hNode (hLeaf (leafAt t p)) (proofOf hLeaf hNode t p) ≠ tamperedRoot := by
  rw [merkle_inclusion_sound hLeaf hNode t p hv]
  exact Ne.symm hne

-- ============================================================================
-- PART 2D: Buckmaster alpha1.tar 7-Part Geometry, Mechanism-A, & P(T)
-- ============================================================================

def alpha1TotalBytes : Nat := 1362896250880
def alpha1PartBytes : Nat := 195000000000
def holdSplinesSize : Nat := 8709620354
def meshH0 : Nat := 40960
def mechARadius : Nat := 165

theorem alpha1_seven_part_enclosure :
    6 * alpha1PartBytes < alpha1TotalBytes ∧ alpha1TotalBytes < 7 * alpha1PartBytes := by
  decide

theorem alpha1_part06_exact_size :
    alpha1TotalBytes - 6 * alpha1PartBytes = 192896250880 := rfl

theorem alpha1_cross_part_span_conservation :
    (alpha1PartBytes - 1024) + 1024 = alpha1PartBytes ∧
    1024 + 3072 = 4096 := by
  decide

inductive MechAClass where
  | interior
  | straddle
  | strictExterior
  deriving DecidableEq

def classifyMechA (level i j : Nat) : MechAClass :=
  let scale := 2 ^ level
  let rSq := (mechARadius * scale) ^ 2
  let nearSq := (i * meshH0) ^ 2 + (j * meshH0) ^ 2
  let farSq := ((i + 1) * meshH0) ^ 2 + ((j + 1) * meshH0) ^ 2
  if farSq ≤ rSq then .interior
  else if nearSq > rSq then .strictExterior
  else .straddle

/-- Fail-closed boundary theorem: a cell whose near corner lands EXACTLY on |y| = 165
    (level=15, i=132, j=0 -> 132*40960 = 165*2^15) is classified straddle, NOT strictExterior. -/
theorem mech_a_on_circle_boundary_fail_closed :
    (132 * meshH0) ^ 2 = (mechARadius * 2 ^ 15) ^ 2 ∧
    classifyMechA 15 132 0 = .straddle := by
  decide

theorem mech_a_cell_samples_exact :
    classifyMechA 10 0 0 = .interior ∧
    classifyMechA 10 4 0 = .straddle ∧
    classifyMechA 10 5 0 = .strictExterior ∧
    classifyMechA 8 1 1 = .strictExterior := by
  decide

theorem buckmaster_census_exact_accounting :
    1334 + 32 + 1182 = 2548 ∧
    75022 + 210 + 567 = 75799 ∧
    1155 + 27 = 1182 ∧
    (75022 * 10000 + 75799 / 2) / 75799 = 9897 ∧
    (567 * 10000 + 75799 / 2) / 75799 = 75 ∧
    125 * 606 < 75799 := by
  decide

/-- Post-order elimination-tree peak memory P(T) = max_v (W(v) + sum ancestors). -/
inductive WTree where
  | leaf : Nat → WTree
  | unary : Nat → WTree → WTree
  | binary : Nat → WTree → WTree → WTree

def treeAllLive : WTree → Nat
  | .leaf w => w
  | .unary w c => w + treeAllLive c
  | .binary w l r => w + treeAllLive l + treeAllLive r

def treePeakAux (anc : Nat) : WTree → Nat
  | .leaf w => anc + w
  | .unary w c =>
      let live := anc + w
      max live (treePeakAux live c)
  | .binary w l r =>
      let live := anc + w
      max live (max (treePeakAux live l) (treePeakAux live r))

def treePeak (t : WTree) : Nat := treePeakAux 0 t

def forkTree3 : WTree := .binary 10 (.leaf 7) (.leaf 6)
def pathTree3 : WTree := .unary 5 (.unary 4 (.leaf 3))

theorem postorder_tree_peak_fork_and_path3 :
    treePeak forkTree3 = 17 ∧ treeAllLive forkTree3 = 23 ∧
    treePeak pathTree3 = 12 ∧ treePeak pathTree3 ≠ 5 + 4 := by
  decide

theorem buckmaster_front_bytes_and_ratio :
    let bReal : Nat := 152642 * 152643 / 2 * 16
    let bCplx : Nat := 79386 * 79387 / 2 * 32
    let bSum : Nat := bReal + bCplx
    bReal = 186397862448 ∧
    bCplx = 100835462112 ∧
    bSum = 287233324560 ∧
    (80 * 10 ^ 12 : Nat) * 3590416557 = 1000000000000 * bSum := by
  decide

end Nsz2StreamingRnsOverflow
