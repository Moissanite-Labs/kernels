/-
  RolKSwizzleOptimalityCore.lean
  Standalone pure-Init Lean 4.37.1 formalization (zero Mathlib, zero external
  dependencies) for Moissanite-Labs/kernels:
    Pillar A : Universal Euler-Knut Vik Even-2m Nonlinear Impossibility
               (for EVERY m >= 1, NO arbitrary nonlinear Latin-square swizzle
               achieves (1,1,1,*) on rows, cols, and broken diagonals/anti-diags).
    Pillar B : Universal Affine-2^k Ceiling (for EVERY k >= 2 and ALL odd slopes
               (a, b), affine (a*r + b*c) mod 2^k suffers max(diag, anti) >= 4)
               + linear 4-axis gcd(n, 6) = 1 criterion.
    Pillar C : Universal 1-Cycle Nonlinear rol_k Breakthrough: for EVERY k >= 2,
               (c + rol_k(r, 1)) mod 2^k achieves exact (1, 1, 2, 2) (attaining
               the exact Pillar-A nonlinear optimum 2!), plus exact n = 32
               6-pattern (row, col, diag, anti, 8x4, 4x8) strict Pareto dominance
               of (c + rol_5(r, 2)) mod 32 over GPU XOR and affine (c + 3*r) mod 32.
-/

namespace RolKSwizzleOptimalityCore

/- ==========================================================================
   PILLAR A: Universal Euler-Knut Vik Even-2m Nonlinear Impossibility
   ========================================================================== -/

def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f (Fin.last n)

theorem sumFin_add (n : Nat) (f g : Fin n → Int) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_sub (n : Nat) (f g : Fin n → Int) :
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_emod (n : Nat) (m : Int) (f g : Fin n → Int)
    (h : ∀ i : Fin n, f i % m = g i % m) :
    sumFin n f % m = sumFin n g % m := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    have hprev := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    have hlast := h (Fin.last n)
    rw [Int.add_emod, hprev, hlast, ← Int.add_emod]

private theorem sumFin_point_update :
    ∀ (n : Nat) (f : Fin n → Int) (k : Fin n) (v : Int),
      sumFin n (fun i => if i = k then v else f i) = sumFin n f - f k + v
  | 0, _, k, _ => absurd k.isLt (Nat.not_lt_zero _)
  | n + 1, f, k, v => by
    simp only [sumFin]
    by_cases hk : k = Fin.last n
    · subst hk
      have hne : ∀ i : Fin n, i.castSucc ≠ Fin.last n := fun i h => by
        have := congrArg Fin.val h; simp [Fin.castSucc, Fin.last] at this; omega
      have hcongr : sumFin n (fun i => if i.castSucc = Fin.last n then v else f i.castSucc) =
                    sumFin n (fun i => f i.castSucc) := by
        congr 1; funext i; simp [hne i]
      rw [hcongr]; simp
    · have hklt : k.val < n := by
        have hlt := k.isLt
        have hne : k.val ≠ n := fun h => hk (Fin.ext h)
        omega
      let k' : Fin n := ⟨k.val, hklt⟩
      have hk_eq : k'.castSucc = k := Fin.ext rfl
      have hcongr : sumFin n (fun i => if i.castSucc = k then v else f i.castSucc) =
                    sumFin n (fun i => if i = k' then v else f i.castSucc) := by
        congr 1; funext i
        have hiff : i.castSucc = k ↔ i = k' := by
          constructor
          · intro h
            exact Fin.ext (by simpa [k'] using congrArg (Fin.val (n := n + 1)) h)
          · intro h; subst h; exact hk_eq
        simp only [hiff]
      have hlast : (if Fin.last n = k then v else f (Fin.last n)) = f (Fin.last n) := by
        have : Fin.last n ≠ k := fun h => hk h.symm
        simp [this]
      rw [hcongr, hlast, sumFin_point_update n (fun i => f i.castSucc) k' v, hk_eq]
      omega

private def swapLast {n : Nat} (k i : Fin (n + 1)) : Fin (n + 1) :=
  if i = k then Fin.last n else if i = Fin.last n then k else i

private theorem swapLast_involutive {n : Nat} (k i : Fin (n + 1)) :
    swapLast k (swapLast k i) = i := by
  simp only [swapLast]
  by_cases h1 : i = k
  · subst h1; by_cases h2 : Fin.last n = i <;> simp [h2]
  · by_cases h2 : i = Fin.last n
    · subst h2; simp [h1]
    · simp [h1, h2]

private theorem sumFin_swapLast (n : Nat) (f : Fin (n + 1) → Int) (k : Fin (n + 1)) :
    sumFin (n + 1) (fun i => f (swapLast k i)) = sumFin (n + 1) f := by
  by_cases hk : k = Fin.last n
  · subst hk
    congr 1; funext i; simp only [swapLast]
    by_cases h : i = Fin.last n <;> simp [h]
  · have hklt : k.val < n := by
      have hlt := k.isLt; have hne : k.val ≠ n := fun h => hk (Fin.ext h); omega
    let k' : Fin n := ⟨k.val, hklt⟩
    have hk_eq : k'.castSucc = k := Fin.ext rfl
    simp only [sumFin]
    have hlast : swapLast k (Fin.last n) = k := by
      simp only [swapLast]; have : Fin.last n ≠ k := fun h => hk h.symm; simp [this]
    have hcongr : sumFin n (fun i => f (swapLast k i.castSucc)) =
                  sumFin n (fun i => if i = k' then f (Fin.last n) else f i.castSucc) := by
      congr 1; funext i
      have hneL : i.castSucc ≠ Fin.last n := fun h => by
        have := congrArg Fin.val h; simp [Fin.castSucc, Fin.last] at this; omega
      simp only [swapLast, hneL, ite_false]
      have hiff : i.castSucc = k ↔ i = k' := by
        constructor
        · intro h
          exact Fin.ext (by simpa [k'] using congrArg (Fin.val (n := n + 1)) h)
        · intro h; subst h; exact hk_eq
      simp only [hiff]
      by_cases hi : i = k' <;> simp [hi]
    rw [hcongr, hlast, sumFin_point_update n (fun i => f i.castSucc) k' (f (Fin.last n)), hk_eq]
    omega

/-- T1: Universal permutation invariance of finite sums in pure Init:
    summing `f (p i)` over any bijection `(p, q)` of `Fin n` equals `sumFin n f`. -/
theorem sumFin_bijection (n : Nat) (f : Fin n → Int) (p q : Fin n → Fin n)
    (hpq : ∀ i, p (q i) = i) (hqp : ∀ i, q (p i) = i) :
    sumFin n (fun i => f (p i)) = sumFin n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    let k := q (Fin.last n)
    have hpk : p k = Fin.last n := hpq (Fin.last n)
    let p' : Fin (n + 1) → Fin (n + 1) := fun i => p (swapLast k i)
    let q' : Fin (n + 1) → Fin (n + 1) := fun i => swapLast k (q i)
    have hp'_last : p' (Fin.last n) = Fin.last n := by
      have hsw : swapLast k (Fin.last n) = k := by
        simp only [swapLast]
        by_cases hk : Fin.last n = k <;> simp [hk]
      show p (swapLast k (Fin.last n)) = Fin.last n
      rw [hsw]; exact hpk
    have hq'_last : q' (Fin.last n) = Fin.last n := by
      simp only [q', k, swapLast, ite_true]
    have hp'q' : ∀ i, p' (q' i) = i := fun i => by
      simp only [p', q', swapLast_involutive, hpq]
    have hq'p' : ∀ i, q' (p' i) = i := fun i => by
      simp only [p', q', hqp, swapLast_involutive]
    have hswap := sumFin_swapLast n (fun i => f (p i)) k
    rw [← hswap]
    change sumFin (n + 1) (fun i => f (p' i)) = sumFin (n + 1) f
    simp only [sumFin, hp'_last]
    have hp'_lt : ∀ i : Fin n, (p' i.castSucc).val < n := fun i => by
      have hne : p' i.castSucc ≠ Fin.last n := fun h => by
        have h1 := congrArg q' h
        rw [hq'p', hq'_last] at h1
        have := congrArg Fin.val h1; simp [Fin.castSucc, Fin.last] at this; omega
      have hlt := (p' i.castSucc).isLt
      have hnev : (p' i.castSucc).val ≠ n := fun hv => hne (Fin.ext hv)
      omega
    have hq'_lt : ∀ i : Fin n, (q' i.castSucc).val < n := fun i => by
      have hne : q' i.castSucc ≠ Fin.last n := fun h => by
        have h1 := congrArg p' h
        rw [hp'q', hp'_last] at h1
        have := congrArg Fin.val h1; simp [Fin.castSucc, Fin.last] at this; omega
      have hlt := (q' i.castSucc).isLt
      have hnev : (q' i.castSucc).val ≠ n := fun hv => hne (Fin.ext hv)
      omega
    let pSub : Fin n → Fin n := fun i => ⟨(p' i.castSucc).val, hp'_lt i⟩
    let qSub : Fin n → Fin n := fun i => ⟨(q' i.castSucc).val, hq'_lt i⟩
    have hsub_cast_p : ∀ i : Fin n, (pSub i).castSucc = p' i.castSucc := fun i => Fin.ext rfl
    have hsub_cast_q : ∀ i : Fin n, (qSub i).castSucc = q' i.castSucc := fun i => Fin.ext rfl
    have hpqSub : ∀ i, pSub (qSub i) = i := fun i => by
      apply Fin.ext
      have h1 : (pSub (qSub i)).castSucc = i.castSucc := by
        rw [hsub_cast_p, hsub_cast_q, hp'q']
      exact congrArg (Fin.val (n := n + 1)) h1
    have hqpSub : ∀ i, qSub (pSub i) = i := fun i => by
      apply Fin.ext
      have h1 : (qSub (pSub i)).castSucc = i.castSucc := by
        rw [hsub_cast_q, hsub_cast_p, hq'p']
      exact congrArg (Fin.val (n := n + 1)) h1
    have hred : sumFin n (fun i => f (p' i.castSucc)) =
                sumFin n (fun i => f (pSub i).castSucc) := rfl
    rw [hred, ih (fun i => f i.castSucc) pSub qSub hpqSub hqpSub]

/-- T2: Gauss triangular-sum identity `2 * sum_{i < n} i = n * (n - 1)`. -/
theorem sumFin_id_twice (n : Nat) :
    2 * sumFin n (fun i => (i.val : Int)) = (n : Int) * ((n : Int) - 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin, Fin.castSucc, Fin.last]
    grind

/-- T3: Even-modulus parity residue: `sum_{i < 2m} i ≡ m (mod 2m)`, hence nonzero
    for all `m >= 1`. -/
theorem sumFin_id_even_mod (m : Nat) (hm : m ≥ 1) :
    sumFin (2 * m) (fun i => (i.val : Int)) % (2 * m : Int) = (m : Int) := by
  have hg := sumFin_id_twice (2 * m)
  have hval : sumFin (2 * m) (fun i => (i.val : Int)) = (m : Int) * (2 * (m : Int) - 1) := by grind
  rw [hval]
  have hrew : (m : Int) * (2 * (m : Int) - 1) = (m : Int) + ((m : Int) - 1) * (2 * (m : Int)) := by grind
  rw [hrew, Int.add_mul_emod_self_right]
  exact Int.emod_eq_of_lt (by omega) (by omega)

/-- T4: UNIVERSAL EULER-KNUT VIK EVEN-2m NONLINEAR MAIN-DIAGONAL IMPOSSIBILITY.
    For EVERY `m >= 1` (`n = 2m`), NO arbitrary (linear or nonlinear!) Latin-square
    swizzle can have a 1-way broken-diagonal transversal `r ↦ (r - c r) mod 2m`. -/
theorem euler_even_nonlinear_diag_impossibility (m : Nat) (hm : m ≥ 1)
    (c cInv d dInv : Fin (2 * m) → Fin (2 * m))
    (hcc : ∀ i, c (cInv i) = i) (hc' : ∀ i, cInv (c i) = i)
    (hdd : ∀ i, d (dInv i) = i) (hd' : ∀ i, dInv (d i) = i)
    (hdiag : ∀ r : Fin (2 * m), ((r.val : Int) - ((c r).val : Int)) % (2 * m : Int) = ((d r).val : Int)) :
    False := by
  have hmod : sumFin (2 * m) (fun r => (r.val : Int) - ((c r).val : Int)) % (2 * m : Int) =
              sumFin (2 * m) (fun r => ((d r).val : Int)) % (2 * m : Int) := by
    apply sumFin_emod
    intro r
    rw [hdiag r]
    exact (Int.emod_eq_of_lt (by omega) (by have := (d r).isLt; omega)).symm
  have hlhs : sumFin (2 * m) (fun r => (r.val : Int) - ((c r).val : Int)) = 0 := by
    rw [sumFin_sub, sumFin_bijection (2 * m) (fun i => (i.val : Int)) c cInv hcc hc']
    omega
  have hrhs : sumFin (2 * m) (fun r => ((d r).val : Int)) % (2 * m : Int) = (m : Int) := by
    rw [sumFin_bijection (2 * m) (fun i => (i.val : Int)) d dInv hdd hd']
    exact sumFin_id_even_mod m hm
  rw [hlhs, Int.zero_emod, hrhs] at hmod
  omega

/-- T5: UNIVERSAL EULER-KNUT VIK EVEN-2m NONLINEAR ANTI-DIAGONAL IMPOSSIBILITY.
    For EVERY `m >= 1` (`n = 2m`), NO arbitrary (linear or nonlinear!) Latin-square
    swizzle can have a 1-way broken anti-diagonal transversal `r ↦ (r + c r) mod 2m`. -/
theorem euler_even_nonlinear_antidiag_impossibility (m : Nat) (hm : m ≥ 1)
    (c cInv s sInv : Fin (2 * m) → Fin (2 * m))
    (hcc : ∀ i, c (cInv i) = i) (hc' : ∀ i, cInv (c i) = i)
    (hss : ∀ i, s (sInv i) = i) (hs' : ∀ i, sInv (s i) = i)
    (hanti : ∀ r : Fin (2 * m), ((r.val : Int) + ((c r).val : Int)) % (2 * m : Int) = ((s r).val : Int)) :
    False := by
  have hmod : sumFin (2 * m) (fun r => (r.val : Int) + ((c r).val : Int)) % (2 * m : Int) =
              sumFin (2 * m) (fun r => ((s r).val : Int)) % (2 * m : Int) := by
    apply sumFin_emod
    intro r
    rw [hanti r]
    exact (Int.emod_eq_of_lt (by omega) (by have := (s r).isLt; omega)).symm
  have hlhs : sumFin (2 * m) (fun r => (r.val : Int) + ((c r).val : Int)) % (2 * m : Int) = 0 := by
    rw [sumFin_add, sumFin_bijection (2 * m) (fun i => (i.val : Int)) c cInv hcc hc']
    have hg := sumFin_id_twice (2 * m)
    have hsum : sumFin (2 * m) (fun i => (i.val : Int)) + sumFin (2 * m) (fun i => (i.val : Int)) =
                (2 * (m : Int) - 1) * (2 * m : Int) := by grind
    rw [hsum, Int.mul_emod_left]
  have hrhs : sumFin (2 * m) (fun r => ((s r).val : Int)) % (2 * m : Int) = (m : Int) := by
    rw [sumFin_bijection (2 * m) (fun i => (i.val : Int)) s sInv hss hs']
    exact sumFin_id_even_mod m hm
  rw [hlhs, hrhs] at hmod
  omega

/- ==========================================================================
   PILLAR B: Universal Affine-2^k Ceiling (max(diag, anti) >= 4) & gcd(n,6)=1
   ========================================================================== -/

def affineBank (n a b r c : Nat) : Nat := (a * r + b * c) % n

/-- T6: For ANY two odd integers a, b, either 4 | (a + b) or 4 | (a - b). -/
theorem odd_sum_or_diff_div4 (a b : Int) (ha : a % 2 = 1) (hb : b % 2 = 1) :
    (a + b) % 4 = 0 ∨ (a - b) % 4 = 0 := by
  omega

private theorem pow2_eq_four_mul (k : Nat) (hk : k ≥ 2) :
    2 ^ k = 4 * 2 ^ (k - 2) := by
  have h1 : k = (k - 2) + 2 := by omega
  conv => lhs; rw [h1, Nat.pow_add]
  omega

private theorem step_mul_mod_pow2 (k : Nat) (hk : k ≥ 2) (slope : Int) (h4 : slope % 4 = 0)
    (j : Nat) : (slope * ((j * 2 ^ (k - 2) : Nat) : Int)) % ((2 ^ k : Nat) : Int) = 0 := by
  have hdiv : ∃ q : Int, slope = 4 * q := ⟨slope / 4, by omega⟩
  rcases hdiv with ⟨q, hq⟩
  have hp : ((2 ^ k : Nat) : Int) = 4 * ((2 ^ (k - 2) : Nat) : Int) := by
    have h := congrArg (fun x : Nat => (x : Int)) (pow2_eq_four_mul k hk)
    simpa [Int.natCast_mul] using h
  have hmul : slope * ((j * 2 ^ (k - 2) : Nat) : Int) = (q * (j : Int)) * ((2 ^ k : Nat) : Int) := by
    rw [hq, hp, Int.natCast_mul]
    grind
  rw [hmul, Int.mul_emod_left]

/-- T7: UNIVERSAL AFFINE-2^k WALL (ALL k >= 2, ALL ODD SLOPES a, b):
    Every row/col conflict-free affine swizzle `(a * r + b * c) mod 2^k`
    exhibits FOUR pairwise-distinct rows `0, Q, 2Q, 3Q` (where `Q = 2^(k-2)`)
    colliding onto the EXACT SAME BANK on either the main diagonal (`c = r`)
    or the anti-diagonal (`c = (2^k - r) mod 2^k`), proving `max(diag, anti) >= 4`! -/
theorem affine_pow2_worst_diag_ge_4 (k : Nat) (hk : k ≥ 2) (a b : Nat)
    (ha : a % 2 = 1) (hb : b % 2 = 1) :
    let Q := 2 ^ (k - 2)
    let N := 2 ^ k
    (0 < Q ∧ Q < 2 * Q ∧ 2 * Q < 3 * Q ∧ 3 * Q < N) ∧
    ((affineBank N a b 0 0 = affineBank N a b Q Q ∧
      affineBank N a b 0 0 = affineBank N a b (2 * Q) (2 * Q) ∧
      affineBank N a b 0 0 = affineBank N a b (3 * Q) (3 * Q)) ∨
     (affineBank N a b 0 0 = affineBank N a b Q (N - Q) ∧
      affineBank N a b 0 0 = affineBank N a b (2 * Q) (N - 2 * Q) ∧
      affineBank N a b 0 0 = affineBank N a b (3 * Q) (N - 3 * Q))) := by
  have hN : 2 ^ k = 4 * 2 ^ (k - 2) := pow2_eq_four_mul k hk
  have hQpos : 2 ^ (k - 2) ≥ 1 := Nat.one_le_two_pow
  refine ⟨⟨by omega, by omega, by omega, by omega⟩, ?_⟩
  have h4 : ((a : Int) + (b : Int)) % 4 = 0 ∨ ((a : Int) - (b : Int)) % 4 = 0 :=
    odd_sum_or_diff_div4 a b (by omega) (by omega)
  rcases h4 with hplus | hminus
  · left
    have hstep : ∀ j : Nat, affineBank (2 ^ k) a b (j * 2 ^ (k - 2)) (j * 2 ^ (k - 2)) = 0 := by
      intro j
      simp only [affineBank]
      have hdiv : ∃ q : Nat, a + b = 4 * q := ⟨(a + b) / 4, by omega⟩
      rcases hdiv with ⟨q, hq⟩
      have hrew : a * (j * 2 ^ (k - 2)) + b * (j * 2 ^ (k - 2)) = (q * j) * (2 ^ k) := by
        rw [hN]; grind
      rw [hrew, Nat.mul_mod_left]
    have h0 : affineBank (2 ^ k) a b 0 0 = 0 := by simp [affineBank]
    have h1 := hstep 1; simp only [Nat.one_mul] at h1
    have h2 := hstep 2
    have h3 := hstep 3
    exact ⟨by omega, by omega, by omega⟩
  · right
    have hstep : ∀ j : Nat, j ≤ 3 →
        affineBank (2 ^ k) a b (j * 2 ^ (k - 2)) (2 ^ k - j * 2 ^ (k - 2)) = 0 := by
      intro j hj
      simp only [affineBank]
      have hle : j * 2 ^ (k - 2) ≤ 2 ^ k := by
        rw [hN]
        exact Nat.mul_le_mul_right (2 ^ (k - 2)) (by omega)
      have hInt : (((a * (j * 2 ^ (k - 2)) + b * (2 ^ k - j * 2 ^ (k - 2))) : Nat) : Int) % ((2 ^ k : Nat) : Int) = 0 := by
        have hcast : ((2 ^ k - j * 2 ^ (k - 2) : Nat) : Int) = ((2 ^ k : Nat) : Int) - ((j * 2 ^ (k - 2) : Nat) : Int) :=
          Int.ofNat_sub hle
        have hrew : (((a * (j * 2 ^ (k - 2)) + b * (2 ^ k - j * 2 ^ (k - 2))) : Nat) : Int) =
                    ((a : Int) - (b : Int)) * ((j * 2 ^ (k - 2) : Nat) : Int) + (b : Int) * ((2 ^ k : Nat) : Int) := by
          simp only [Int.natCast_add, Int.natCast_mul, hcast]
          grind
        rw [hrew, Int.add_mul_emod_self_right]
        exact step_mul_mod_pow2 k hk ((a : Int) - (b : Int)) hminus j
      have hNatMod : (((a * (j * 2 ^ (k - 2)) + b * (2 ^ k - j * 2 ^ (k - 2))) % 2 ^ k : Nat) : Int) = (0 : Int) := by
        rw [Int.natCast_emod]
        exact hInt
      exact Int.ofNat.inj hNatMod
    have h0 : affineBank (2 ^ k) a b 0 0 = 0 := by simp [affineBank]
    have h1 := hstep 1 (by omega); simp only [Nat.one_mul] at h1
    have h2 := hstep 2 (by omega)
    have h3 := hstep 3 (by omega)
    exact ⟨by omega, by omega, by omega⟩

/-- T8: Universal linear 4-axis obstruction for multiples of 2 or 3, and
    universal `(a, b) = (1, 2)` witness whenever `gcd(n, 6) = 1`. -/
theorem linear_4axis_gcd6_dichotomy (n : Nat) :
    (2 ∣ n → ∀ a b : Nat, Nat.gcd a n = 1 → Nat.gcd b n = 1 → Nat.gcd (a + b) n ≠ 1) ∧
    (3 ∣ n → ∀ a b : Nat, Nat.gcd a n = 1 → Nat.gcd b n = 1 →
      Nat.gcd (a + b) n ≠ 1 ∨ Nat.gcd (if a ≥ b then a - b else b - a) n ≠ 1) ∧
    (Nat.gcd n 6 = 1 →
      Nat.gcd 1 n = 1 ∧ Nat.gcd 2 n = 1 ∧ Nat.gcd (1 + 2) n = 1 ∧ Nat.gcd (2 - 1) n = 1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ⟨m, hm⟩ a b ha hb hsum
    have ha2 : a % 2 = 1 := by
      by_cases h : a % 2 = 0
      · have hd : 2 ∣ Nat.gcd a n := Nat.dvd_gcd ⟨a / 2, by omega⟩ ⟨m, hm⟩
        rw [ha] at hd; omega
      · omega
    have hb2 : b % 2 = 1 := by
      by_cases h : b % 2 = 0
      · have hd : 2 ∣ Nat.gcd b n := Nat.dvd_gcd ⟨b / 2, by omega⟩ ⟨m, hm⟩
        rw [hb] at hd; omega
      · omega
    have hd : 2 ∣ Nat.gcd (a + b) n := Nat.dvd_gcd ⟨(a + b) / 2, by omega⟩ ⟨m, hm⟩
    rw [hsum] at hd; omega
  · intro ⟨m, hm⟩ a b ha hb
    have ha3 : a % 3 = 1 ∨ a % 3 = 2 := by
      by_cases h : a % 3 = 0
      · have hd : 3 ∣ Nat.gcd a n := Nat.dvd_gcd ⟨a / 3, by omega⟩ ⟨m, hm⟩
        rw [ha] at hd; omega
      · omega
    have hb3 : b % 3 = 1 ∨ b % 3 = 2 := by
      by_cases h : b % 3 = 0
      · have hd : 3 ∣ Nat.gcd b n := Nat.dvd_gcd ⟨b / 3, by omega⟩ ⟨m, hm⟩
        rw [hb] at hd; omega
      · omega
    rcases ha3 with ha1 | ha2 <;> rcases hb3 with hb1 | hb2
    · right; intro hdiff
      have h3d : 3 ∣ (if a ≥ b then a - b else b - a) := by
        split
        · exact ⟨(a - b) / 3, by omega⟩
        · exact ⟨(b - a) / 3, by omega⟩
      have hd : 3 ∣ Nat.gcd (if a ≥ b then a - b else b - a) n := Nat.dvd_gcd h3d ⟨m, hm⟩
      rw [hdiff] at hd; omega
    · left; intro hsum
      have hd : 3 ∣ Nat.gcd (a + b) n := Nat.dvd_gcd ⟨(a + b) / 3, by omega⟩ ⟨m, hm⟩
      rw [hsum] at hd; omega
    · left; intro hsum
      have hd : 3 ∣ Nat.gcd (a + b) n := Nat.dvd_gcd ⟨(a + b) / 3, by omega⟩ ⟨m, hm⟩
      rw [hsum] at hd; omega
    · right; intro hdiff
      have h3d : 3 ∣ (if a ≥ b then a - b else b - a) := by
        split
        · exact ⟨(a - b) / 3, by omega⟩
        · exact ⟨(b - a) / 3, by omega⟩
      have hd : 3 ∣ Nat.gcd (if a ≥ b then a - b else b - a) n := Nat.dvd_gcd h3d ⟨m, hm⟩
      rw [hdiff] at hd; omega
  · intro h6
    have h2 : Nat.gcd 2 n = 1 := by
      have hd : Nat.gcd 2 n ∣ Nat.gcd n 6 := by
        rw [Nat.gcd_comm 2 n]
        exact Nat.dvd_gcd (Nat.gcd_dvd_left n 2) (Nat.dvd_trans (Nat.gcd_dvd_right n 2) ⟨3, rfl⟩)
      rw [h6] at hd; exact Nat.eq_one_of_dvd_one hd
    have h3 : Nat.gcd 3 n = 1 := by
      have hd : Nat.gcd 3 n ∣ Nat.gcd n 6 := by
        rw [Nat.gcd_comm 3 n]
        exact Nat.dvd_gcd (Nat.gcd_dvd_left n 3) (Nat.dvd_trans (Nat.gcd_dvd_right n 3) ⟨2, rfl⟩)
      rw [h6] at hd; exact Nat.eq_one_of_dvd_one hd
    exact ⟨Nat.gcd_one_left n, h2, h3, Nat.gcd_one_left n⟩

/- ==========================================================================
   PILLAR C: Universal 1-Cycle Nonlinear rol_k Breakthrough (ALL k >= 2)
             + Exact n = 32 Strict Pareto Dominance (All 6 Patterns)
   ========================================================================== -/

/-- 1-cycle left bit-rotation by 1 bit on k-bit integers (`0 <= r < 2^k`). -/
def rol1 (k r : Nat) : Nat :=
  ((2 * r) % (2 ^ k)) + (r / (2 ^ (k - 1)))

/-- 1-cycle right bit-rotation by 1 bit (exact inverse of `rol1`). -/
def ror1 (k x : Nat) : Nat :=
  (x / 2) + (x % 2) * (2 ^ (k - 1))

/-- Nonlinear 1-cycle swizzle: `B(r, c) = (c + rol_k(r, 1)) mod 2^k`. -/
def rol1Bank (k r c : Nat) : Nat :=
  (c + rol1 k r) % (2 ^ k)

private theorem pow2_eq_two_mul (k : Nat) (hk : k ≥ 1) : 2 ^ k = 2 * 2 ^ (k - 1) := by
  have h1 : k = (k - 1) + 1 := by omega
  conv => lhs; rw [h1, Nat.pow_succ]
  omega

/-- T9: Piecewise exact form of `rol1 k r` on the two halves `[0, 2^(k-1))` and `[2^(k-1), 2^k)`. -/
theorem rol1_piecewise (k r : Nat) (hk : k ≥ 2) (hr : r < 2 ^ k) :
    (r < 2 ^ (k - 1) → rol1 k r = 2 * r) ∧
    (2 ^ (k - 1) ≤ r → rol1 k r = 2 * r - 2 ^ k + 1) := by
  have hN : 2 ^ k = 2 * 2 ^ (k - 1) := pow2_eq_two_mul k (by omega)
  have hH : 2 ^ (k - 1) ≥ 1 := Nat.one_le_two_pow
  constructor
  · intro hlo
    simp only [rol1]
    have hdiv : r / 2 ^ (k - 1) = 0 := Nat.div_eq_of_lt hlo
    have hmod : (2 * r) % 2 ^ k = 2 * r := Nat.mod_eq_of_lt (by omega)
    omega
  · intro hhi
    simp only [rol1]
    have hdiv : r / 2 ^ (k - 1) = 1 := by
      have hrew : r = (r - 2 ^ (k - 1)) + 1 * 2 ^ (k - 1) := by omega
      conv => lhs; rw [hrew]
      rw [Nat.add_mul_div_right _ _ hH, Nat.div_eq_of_lt (by omega)]
    have hmod : (2 * r) % 2 ^ k = 2 * r - 2 ^ k := by
      have hrew : 2 * r = (2 * r - 2 ^ k) + 2 ^ k := by omega
      conv => lhs; rw [hrew]
      rw [Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    omega

/-- T10: Range preservation: `rol1 k` maps `[0, 2^k)` into `[0, 2^k)`. -/
theorem rol1_lt (k r : Nat) (hk : k ≥ 2) (hr : r < 2 ^ k) : rol1 k r < 2 ^ k := by
  have hN : 2 ^ k = 2 * 2 ^ (k - 1) := pow2_eq_two_mul k (by omega)
  have ⟨hlo, hhi⟩ := rol1_piecewise k r hk hr
  by_cases h : r < 2 ^ (k - 1)
  · rw [hlo h]; omega
  · rw [hhi (by omega)]; omega

/-- T11: Exact bijection for ALL `k >= 2`: `ror1 k (rol1 k r) = r` and `rol1 k (ror1 k x) = x`. -/
theorem rol1_bijection (k : Nat) (hk : k ≥ 2) :
    (∀ r, r < 2 ^ k → ror1 k (rol1 k r) = r) ∧
    (∀ x, x < 2 ^ k → ror1 k x < 2 ^ k ∧ rol1 k (ror1 k x) = x) := by
  have hN : 2 ^ k = 2 * 2 ^ (k - 1) := pow2_eq_two_mul k (by omega)
  have hH : 2 ^ (k - 1) ≥ 1 := Nat.one_le_two_pow
  constructor
  · intro r hr
    have ⟨hlo, hhi⟩ := rol1_piecewise k r hk hr
    by_cases h : r < 2 ^ (k - 1)
    · rw [hlo h]; simp only [ror1]
      have hm : (2 * r) % 2 = 0 := by omega
      have hd : (2 * r) / 2 = r := by omega
      rw [hm, hd]; simp
    · rw [hhi (by omega)]; simp only [ror1]
      have hm : (2 * r - 2 ^ k + 1) % 2 = 1 := by omega
      have hd : (2 * r - 2 ^ k + 1) / 2 = r - 2 ^ (k - 1) := by omega
      rw [hm, hd, Nat.one_mul]; omega
  · intro x hx
    have hmod2 : x % 2 = 0 ∨ x % 2 = 1 := by omega
    have hrx : ror1 k x < 2 ^ k := by
      simp only [ror1]
      rcases hmod2 with hp | hp <;> rw [hp] <;> simp <;> omega
    refine ⟨hrx, ?_⟩
    have ⟨hlo, hhi⟩ := rol1_piecewise k (ror1 k x) hk hrx
    rcases hmod2 with hp | hp
    · have hval : ror1 k x = x / 2 := by simp only [ror1, hp, Nat.zero_mul, Nat.add_zero]
      have hlt : ror1 k x < 2 ^ (k - 1) := by rw [hval]; omega
      rw [hlo hlt, hval]; omega
    · have hval : ror1 k x = x / 2 + 2 ^ (k - 1) := by simp only [ror1, hp, Nat.one_mul]
      have hge : 2 ^ (k - 1) ≤ ror1 k x := by rw [hval]; omega
      rw [hhi hge, hval]; omega

private theorem eq_of_sub_emod_zero {M x y : Nat} (hx : x < M) (hy : y < M)
    (h : ((x : Int) - (y : Int)) % (M : Int) = 0) : x = y := by
  rcases Int.dvd_of_emod_eq_zero h with ⟨q, hq⟩
  have hq0 : q = 0 := Decidable.byContradiction fun hne => by
    have hge : q ≥ 1 ∨ q ≤ -1 := by omega
    rcases hge with hp | hn
    · have : (M : Int) * 1 ≤ (M : Int) * q := Int.mul_le_mul_of_nonneg_left hp (Int.natCast_nonneg M)
      omega
    · have : (M : Int) * q ≤ (M : Int) * (-1) := Int.mul_le_mul_of_nonneg_left hn (Int.natCast_nonneg M)
      omega
  rw [hq0, Int.mul_zero] at hq
  omega

/-- T12: Universal 1-way row AND 1-way column conflict freedom for `rol1Bank k` (ALL `k >= 2`). -/
theorem rol1Bank_row_col_1way (k : Nat) (hk : k ≥ 2) :
    (∀ r c1 c2, c1 < 2 ^ k → c2 < 2 ^ k → rol1Bank k r c1 = rol1Bank k r c2 → c1 = c2) ∧
    (∀ c r1 r2, r1 < 2 ^ k → r2 < 2 ^ k → rol1Bank k r1 c = rol1Bank k r2 c → r1 = r2) := by
  constructor
  · intro r c1 c2 hc1 hc2 heq
    simp only [rol1Bank] at heq
    have hmod : ((c1 + rol1 k r : Nat) : Int) % ((2 ^ k : Nat) : Int) =
                ((c2 + rol1 k r : Nat) : Int) % ((2 ^ k : Nat) : Int) := by
      have h := congrArg (fun x : Nat => (x : Int)) heq
      simpa [Int.natCast_emod] using h
    have hdiff : ((c1 : Int) - (c2 : Int)) % ((2 ^ k : Nat) : Int) = 0 := by
      have : ((c1 : Int) - (c2 : Int)) = ((c1 + rol1 k r : Nat) : Int) - ((c2 + rol1 k r : Nat) : Int) := by
        rw [Int.natCast_add, Int.natCast_add]; omega
      rw [this, Int.sub_emod, hmod, Int.sub_self, Int.zero_emod]
    exact eq_of_sub_emod_zero hc1 hc2 hdiff
  · intro c r1 r2 hr1 hr2 heq
    simp only [rol1Bank] at heq
    have hy1 := rol1_lt k r1 hk hr1
    have hy2 := rol1_lt k r2 hk hr2
    have hmod : ((c + rol1 k r1 : Nat) : Int) % ((2 ^ k : Nat) : Int) =
                ((c + rol1 k r2 : Nat) : Int) % ((2 ^ k : Nat) : Int) := by
      have h := congrArg (fun x : Nat => (x : Int)) heq
      simpa [Int.natCast_emod] using h
    have hdiff : ((rol1 k r1 : Int) - (rol1 k r2 : Int)) % ((2 ^ k : Nat) : Int) = 0 := by
      have : ((rol1 k r1 : Int) - (rol1 k r2 : Int)) =
             ((c + rol1 k r1 : Nat) : Int) - ((c + rol1 k r2 : Nat) : Int) := by
        rw [Int.natCast_add, Int.natCast_add]; omega
      rw [this, Int.sub_emod, hmod, Int.sub_self, Int.zero_emod]
    have hyeq : rol1 k r1 = rol1 k r2 := eq_of_sub_emod_zero hy1 hy2 hdiff
    have hinv := (rol1_bijection k hk).1
    have := congrArg (ror1 k) hyeq
    rw [hinv r1 hr1, hinv r2 hr2] at this
    exact this

private theorem pow2_dvd_of_mul_three : ∀ (k : Nat) (x : Int), ((2 ^ k : Nat) : Int) ∣ (3 * x) → ((2 ^ k : Nat) : Int) ∣ x
  | 0, x, _ => ⟨x, by simp⟩
  | k + 1, x, ⟨q, hq⟩ => by
    have hpow : ((2 ^ (k + 1) : Nat) : Int) = 2 * ((2 ^ k : Nat) : Int) := by
      rw [Nat.pow_succ, Int.natCast_mul]; grind
    have h2x : 2 ∣ x := by
      have hq2 : 3 * x = 2 * (((2 ^ k : Nat) : Int) * q) := by
        rw [hpow] at hq; grind
      exact ⟨x / 2, by omega⟩
    rcases h2x with ⟨x', hx'⟩
    have hrec : ((2 ^ k : Nat) : Int) ∣ (3 * x') := by
      refine ⟨q, ?_⟩
      rw [hpow, hx'] at hq
      grind
    rcases pow2_dvd_of_mul_three k x' hrec with ⟨t, ht⟩
    refine ⟨t, ?_⟩
    rw [hpow, hx', ht]; grind

private theorem rol1_plus_r_inj_same_half (k r1 r2 : Nat) (hk : k ≥ 2)
    (hr1 : r1 < 2 ^ k) (hr2 : r2 < 2 ^ k)
    (hsame : (r1 < 2 ^ (k - 1) ∧ r2 < 2 ^ (k - 1)) ∨ (2 ^ (k - 1) ≤ r1 ∧ 2 ^ (k - 1) ≤ r2))
    (hmod : (rol1 k r1 + r1) % 2 ^ k = (rol1 k r2 + r2) % 2 ^ k) :
    r1 = r2 := by
  have ⟨hlo1, hhi1⟩ := rol1_piecewise k r1 hk hr1
  have ⟨hlo2, hhi2⟩ := rol1_piecewise k r2 hk hr2
  have h3mod : (3 * ((r1 : Int) - (r2 : Int))) % ((2 ^ k : Nat) : Int) = 0 := by
    have hI : (((rol1 k r1 + r1 : Nat) : Int) - ((rol1 k r2 + r2 : Nat) : Int)) % ((2 ^ k : Nat) : Int) = 0 := by
      have hm : ((rol1 k r1 + r1 : Nat) : Int) % ((2 ^ k : Nat) : Int) =
                ((rol1 k r2 + r2 : Nat) : Int) % ((2 ^ k : Nat) : Int) := by
        have h := congrArg (fun x : Nat => (x : Int)) hmod
        simpa [Int.natCast_emod] using h
      rw [Int.sub_emod, hm, Int.sub_self, Int.zero_emod]
    rcases hsame with ⟨a1, a2⟩ | ⟨b1, b2⟩
    · rw [hlo1 a1, hlo2 a2] at hI
      have heq : 3 * ((r1 : Int) - (r2 : Int)) = ((2 * r1 + r1 : Nat) : Int) - ((2 * r2 + r2 : Nat) : Int) := by
        rw [Int.natCast_add, Int.natCast_add, Int.natCast_mul, Int.natCast_mul]; omega
      rw [heq]; exact hI
    · rw [hhi1 b1, hhi2 b2] at hI
      have hN : 2 ^ k = 2 * 2 ^ (k - 1) := pow2_eq_two_mul k (by omega)
      have hle1 : 2 ^ k ≤ 2 * r1 := by omega
      have hle2 : 2 ^ k ≤ 2 * r2 := by omega
      have hc1 : ((2 * r1 - 2 ^ k : Nat) : Int) = 2 * (r1 : Int) - ((2 ^ k : Nat) : Int) := by
        rw [Int.ofNat_sub hle1, Int.natCast_mul]; omega
      have hc2 : ((2 * r2 - 2 ^ k : Nat) : Int) = 2 * (r2 : Int) - ((2 ^ k : Nat) : Int) := by
        rw [Int.ofNat_sub hle2, Int.natCast_mul]; omega
      have heq : 3 * ((r1 : Int) - (r2 : Int)) =
                 ((2 * r1 - 2 ^ k + 1 + r1 : Nat) : Int) - ((2 * r2 - 2 ^ k + 1 + r2 : Nat) : Int) := by
        rw [Int.natCast_add, Int.natCast_add, Int.natCast_add, Int.natCast_add, hc1, hc2]; omega
      rw [heq]; exact hI
  have hdvd3 : ((2 ^ k : Nat) : Int) ∣ (3 * ((r1 : Int) - (r2 : Int))) := Int.dvd_of_emod_eq_zero h3mod
  have hdvd : ((2 ^ k : Nat) : Int) ∣ ((r1 : Int) - (r2 : Int)) := pow2_dvd_of_mul_three k _ hdvd3
  rcases hdvd with ⟨q, hq⟩
  have hq0 : q = 0 := Decidable.byContradiction fun hne => by
    have hge : q ≥ 1 ∨ q ≤ -1 := by omega
    rcases hge with hp | hn
    · have : ((2 ^ k : Nat) : Int) * 1 ≤ ((2 ^ k : Nat) : Int) * q :=
        Int.mul_le_mul_of_nonneg_left hp (Int.natCast_nonneg (2 ^ k))
      omega
    · have : ((2 ^ k : Nat) : Int) * q ≤ ((2 ^ k : Nat) : Int) * (-1) :=
        Int.mul_le_mul_of_nonneg_left hn (Int.natCast_nonneg (2 ^ k))
      omega
  rw [hq0, Int.mul_zero] at hq
  omega

/-- T13: UNIVERSAL NONLINEAR MAIN-DIAGONAL <= 2-WAY THEOREM (ALL `k >= 2`):
    On EVERY broken main diagonal `c = (r + 2^k - d) % 2^k`, NO THREE pairwise-
    distinct rows `r1, r2, r3 < 2^k` can hit the same bank under `rol1Bank k`!
    Shatters the universal Pillar-B affine `>= 4` ceiling by 2x for ALL `k >= 2`! -/
theorem rol1Bank_diag_at_most_2way (k d r1 r2 r3 : Nat) (hk : k ≥ 2) (hd : d < 2 ^ k)
    (hr1 : r1 < 2 ^ k) (hr2 : r2 < 2 ^ k) (hr3 : r3 < 2 ^ k)
    (h12 : rol1Bank k r1 ((r1 + 2 ^ k - d) % 2 ^ k) = rol1Bank k r2 ((r2 + 2 ^ k - d) % 2 ^ k))
    (h13 : rol1Bank k r1 ((r1 + 2 ^ k - d) % 2 ^ k) = rol1Bank k r3 ((r3 + 2 ^ k - d) % 2 ^ k)) :
    r1 = r2 ∨ r1 = r3 ∨ r2 = r3 := by
  have hshift : ∀ r, r < 2 ^ k →
      ((rol1Bank k r ((r + 2 ^ k - d) % 2 ^ k) : Int) + (d : Int)) % ((2 ^ k : Nat) : Int) =
      (((rol1 k r + r) % 2 ^ k : Nat) : Int) := by
    intro r hr
    simp only [rol1Bank]
    have h1 : (((r + 2 ^ k - d) % 2 ^ k + rol1 k r) % 2 ^ k : Nat) =
              ((r + 2 ^ k - d) + rol1 k r) % 2 ^ k := by
      rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    rw [h1]
    have hle : d ≤ r + 2 ^ k := by omega
    have hsub : ((r + 2 ^ k - d : Nat) : Int) = (r : Int) + ((2 ^ k : Nat) : Int) - (d : Int) := by
      rw [Int.ofNat_sub hle, Int.natCast_add]
    have hl : ((((r + 2 ^ k - d) + rol1 k r) % 2 ^ k : Nat) : Int) =
              (((r + 2 ^ k - d) + rol1 k r : Nat) : Int) % ((2 ^ k : Nat) : Int) :=
      Int.natCast_emod _ _
    rw [hl, Int.add_emod, Int.emod_emod, ← Int.add_emod]
    have hadd : (((r + 2 ^ k - d) + rol1 k r : Nat) : Int) + (d : Int) =
                ((rol1 k r + r : Nat) : Int) + ((2 ^ k : Nat) : Int) := by
      rw [Int.natCast_add, Int.natCast_add, hsub]; omega
    rw [hadd, Int.add_emod_right, Int.natCast_emod]
  have hm12 : (rol1 k r1 + r1) % 2 ^ k = (rol1 k r2 + r2) % 2 ^ k := by
    have e1 := hshift r1 hr1; have e2 := hshift r2 hr2
    rw [h12] at e1; omega
  have hm13 : (rol1 k r1 + r1) % 2 ^ k = (rol1 k r3 + r3) % 2 ^ k := by
    have e1 := hshift r1 hr1; have e3 := hshift r3 hr3
    rw [h13] at e1; omega
  have hm23 : (rol1 k r2 + r2) % 2 ^ k = (rol1 k r3 + r3) % 2 ^ k := by omega
  -- Pigeonhole across the two halves [0, 2^(k-1)) and [2^(k-1), 2^k)
  by_cases c1 : r1 < 2 ^ (k - 1)
  · by_cases c2 : r2 < 2 ^ (k - 1)
    · left; exact rol1_plus_r_inj_same_half k r1 r2 hk hr1 hr2 (Or.inl ⟨c1, c2⟩) hm12
    · by_cases c3 : r3 < 2 ^ (k - 1)
      · right; left; exact rol1_plus_r_inj_same_half k r1 r3 hk hr1 hr3 (Or.inl ⟨c1, c3⟩) hm13
      · right; right; exact rol1_plus_r_inj_same_half k r2 r3 hk hr2 hr3 (Or.inr ⟨by omega, by omega⟩) hm23
  · by_cases c2 : r2 < 2 ^ (k - 1)
    · by_cases c3 : r3 < 2 ^ (k - 1)
      · right; right; exact rol1_plus_r_inj_same_half k r2 r3 hk hr2 hr3 (Or.inl ⟨c2, c3⟩) hm23
      · right; left; exact rol1_plus_r_inj_same_half k r1 r3 hk hr1 hr3 (Or.inr ⟨by omega, by omega⟩) hm13
    · left; exact rol1_plus_r_inj_same_half k r1 r2 hk hr1 hr2 (Or.inr ⟨by omega, by omega⟩) hm12

private theorem rol1_minus_r_inj_same_half (k r1 r2 : Nat) (hk : k ≥ 2)
    (hr1 : r1 < 2 ^ k) (hr2 : r2 < 2 ^ k)
    (hsame : (r1 < 2 ^ (k - 1) ∧ r2 < 2 ^ (k - 1)) ∨ (2 ^ (k - 1) ≤ r1 ∧ 2 ^ (k - 1) ≤ r2))
    (hmod : ((rol1 k r1 : Int) - (r1 : Int)) % ((2 ^ k : Nat) : Int) = ((rol1 k r2 : Int) - (r2 : Int)) % ((2 ^ k : Nat) : Int)) :
    r1 = r2 := by
  have ⟨hlo1, hhi1⟩ := rol1_piecewise k r1 hk hr1
  have ⟨hlo2, hhi2⟩ := rol1_piecewise k r2 hk hr2
  have hN : 2 ^ k = 2 * 2 ^ (k - 1) := pow2_eq_two_mul k (by omega)
  rcases hsame with ⟨a1, a2⟩ | ⟨b1, b2⟩
  · rw [hlo1 a1, hlo2 a2] at hmod
    have h1 : (((2 * r1 : Nat) : Int) - (r1 : Int)) = (r1 : Int) := by rw [Int.natCast_mul]; omega
    have h2 : (((2 * r2 : Nat) : Int) - (r2 : Int)) = (r2 : Int) := by rw [Int.natCast_mul]; omega
    rw [h1, h2, Int.emod_eq_of_lt (by omega) (by omega), Int.emod_eq_of_lt (by omega) (by omega)] at hmod
    omega
  · rw [hhi1 b1, hhi2 b2] at hmod
    have hle1 : 2 ^ k ≤ 2 * r1 := by omega
    have hle2 : 2 ^ k ≤ 2 * r2 := by omega
    have hc1 : ((2 * r1 - 2 ^ k : Nat) : Int) = 2 * (r1 : Int) - ((2 ^ k : Nat) : Int) := by
      rw [Int.ofNat_sub hle1, Int.natCast_mul]; omega
    have hc2 : ((2 * r2 - 2 ^ k : Nat) : Int) = 2 * (r2 : Int) - ((2 ^ k : Nat) : Int) := by
      rw [Int.ofNat_sub hle2, Int.natCast_mul]; omega
    have h1 : (((2 * r1 - 2 ^ k + 1 : Nat) : Int) - (r1 : Int)) = (r1 : Int) + 1 - ((2 ^ k : Nat) : Int) := by
      rw [Int.natCast_add, hc1]; omega
    have h2 : (((2 * r2 - 2 ^ k + 1 : Nat) : Int) - (r2 : Int)) = (r2 : Int) + 1 - ((2 ^ k : Nat) : Int) := by
      rw [Int.natCast_add, hc2]; omega
    rw [h1, h2, Int.sub_emod_right, Int.sub_emod_right] at hmod
    have hdiff : ((r1 : Int) - (r2 : Int)) % ((2 ^ k : Nat) : Int) = 0 := by
      have : (r1 : Int) - (r2 : Int) = ((r1 : Int) + 1) - ((r2 : Int) + 1) := by omega
      rw [this, Int.sub_emod, hmod, Int.sub_self, Int.zero_emod]
    exact eq_of_sub_emod_zero hr1 hr2 hdiff

/-- T14: UNIVERSAL NONLINEAR ANTI-DIAGONAL <= 2-WAY THEOREM (ALL `k >= 2`):
    On EVERY broken anti-diagonal `c = (s + 2^k - r) % 2^k`, NO THREE pairwise-
    distinct rows `r1, r2, r3 < 2^k` can hit the same bank under `rol1Bank k`! -/
theorem rol1Bank_antidiag_at_most_2way (k s r1 r2 r3 : Nat) (hk : k ≥ 2) (_hs : s < 2 ^ k)
    (hr1 : r1 < 2 ^ k) (hr2 : r2 < 2 ^ k) (hr3 : r3 < 2 ^ k)
    (h12 : rol1Bank k r1 ((s + 2 ^ k - r1) % 2 ^ k) = rol1Bank k r2 ((s + 2 ^ k - r2) % 2 ^ k))
    (h13 : rol1Bank k r1 ((s + 2 ^ k - r1) % 2 ^ k) = rol1Bank k r3 ((s + 2 ^ k - r3) % 2 ^ k)) :
    r1 = r2 ∨ r1 = r3 ∨ r2 = r3 := by
  have hshift : ∀ r, r < 2 ^ k →
      ((rol1Bank k r ((s + 2 ^ k - r) % 2 ^ k) : Int) - (s : Int)) % ((2 ^ k : Nat) : Int) =
      ((rol1 k r : Int) - (r : Int)) % ((2 ^ k : Nat) : Int) := by
    intro r hr
    simp only [rol1Bank]
    have h1 : (((s + 2 ^ k - r) % 2 ^ k + rol1 k r) % 2 ^ k : Nat) =
              ((s + 2 ^ k - r) + rol1 k r) % 2 ^ k := by
      rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    rw [h1]
    have hle : r ≤ s + 2 ^ k := by omega
    have hsub : ((s + 2 ^ k - r : Nat) : Int) = (s : Int) + ((2 ^ k : Nat) : Int) - (r : Int) := by
      rw [Int.ofNat_sub hle, Int.natCast_add]
    have hl : ((((s + 2 ^ k - r) + rol1 k r) % 2 ^ k : Nat) : Int) =
              (((s + 2 ^ k - r) + rol1 k r : Nat) : Int) % ((2 ^ k : Nat) : Int) :=
      Int.natCast_emod _ _
    rw [hl, Int.sub_emod, Int.emod_emod, ← Int.sub_emod]
    have hrew : (((s + 2 ^ k - r) + rol1 k r : Nat) : Int) - (s : Int) =
                ((rol1 k r : Int) - (r : Int)) + ((2 ^ k : Nat) : Int) := by
      rw [Int.natCast_add, hsub]; omega
    rw [hrew, Int.add_emod_right]
  have hm12 : ((rol1 k r1 : Int) - (r1 : Int)) % ((2 ^ k : Nat) : Int) = ((rol1 k r2 : Int) - (r2 : Int)) % ((2 ^ k : Nat) : Int) := by
    have e1 := hshift r1 hr1; have e2 := hshift r2 hr2; rw [h12] at e1; rw [← e1, e2]
  have hm13 : ((rol1 k r1 : Int) - (r1 : Int)) % ((2 ^ k : Nat) : Int) = ((rol1 k r3 : Int) - (r3 : Int)) % ((2 ^ k : Nat) : Int) := by
    have e1 := hshift r1 hr1; have e3 := hshift r3 hr3; rw [h13] at e1; rw [← e1, e3]
  have hm23 : ((rol1 k r2 : Int) - (r2 : Int)) % ((2 ^ k : Nat) : Int) = ((rol1 k r3 : Int) - (r3 : Int)) % ((2 ^ k : Nat) : Int) := by
    rw [← hm12, hm13]
  by_cases c1 : r1 < 2 ^ (k - 1)
  · by_cases c2 : r2 < 2 ^ (k - 1)
    · left; exact rol1_minus_r_inj_same_half k r1 r2 hk hr1 hr2 (Or.inl ⟨c1, c2⟩) hm12
    · by_cases c3 : r3 < 2 ^ (k - 1)
      · right; left; exact rol1_minus_r_inj_same_half k r1 r3 hk hr1 hr3 (Or.inl ⟨c1, c3⟩) hm13
      · right; right; exact rol1_minus_r_inj_same_half k r2 r3 hk hr2 hr3 (Or.inr ⟨by omega, by omega⟩) hm23
  · by_cases c2 : r2 < 2 ^ (k - 1)
    · by_cases c3 : r3 < 2 ^ (k - 1)
      · right; right; exact rol1_minus_r_inj_same_half k r2 r3 hk hr2 hr3 (Or.inl ⟨c2, c3⟩) hm23
      · right; left; exact rol1_minus_r_inj_same_half k r1 r3 hk hr1 hr3 (Or.inr ⟨by omega, by omega⟩) hm13
    · left; exact rol1_minus_r_inj_same_half k r1 r2 hk hr1 hr2 (Or.inr ⟨by omega, by omega⟩) hm12

/-- T15: Tightness witness: `rol1Bank k` attains the exact Pillar-A nonlinear
    lower bound 2 on the anti-diagonal (`r = 0` and `r = 2^k - 1` both hit bank 0). -/
theorem rol1Bank_attains_exact_2way_optimum (k : Nat) (hk : k ≥ 2) :
    0 < 2 ^ k - 1 ∧
    rol1Bank k 0 0 = rol1Bank k (2 ^ k - 1) ((0 + 2 ^ k - (2 ^ k - 1)) % 2 ^ k) := by
  have hN : 2 ^ k = 2 * 2 ^ (k - 1) := pow2_eq_two_mul k (by omega)
  have hH : 2 ^ (k - 1) ≥ 2 := by
    have : 2 ^ 1 ≤ 2 ^ (k - 1) := Nat.pow_le_pow_right (by omega) (by omega)
    omega
  refine ⟨by omega, ?_⟩
  have hhi := (rol1_piecewise k (2 ^ k - 1) hk (by omega)).2 (by omega)
  have hlo := (rol1_piecewise k 0 hk (by omega)).1 (by omega)
  simp only [rol1Bank, hlo, hhi]
  have h1 : (0 + 2 ^ k - (2 ^ k - 1)) % 2 ^ k = 1 := by
    have : 0 + 2 ^ k - (2 ^ k - 1) = 1 := by omega
    rw [this, Nat.mod_eq_of_lt (by omega)]
  rw [h1]
  have h2 : 1 + (2 * (2 ^ k - 1) - 2 ^ k + 1) = 2 ^ k := by omega
  rw [h2, Nat.mod_self]; simp

/- ==========================================================================
   PART D: Exact n = 32 (k = 5, NVIDIA SM_86 Warp Width) 6-Pattern Profiles
           & Strict Pareto Dominance of (c + rol_5(r, 2)) mod 32
   ========================================================================== -/

def rol5 (s r : Nat) : Nat :=
  (((r % 32) * (2 ^ s)) % 32) + ((r % 32) / (2 ^ (5 - s)))

def bankNone32 (_ c : Nat) : Nat := c % 32
def bankXor32 (r c : Nat) : Nat := ((c % 32) ^^^ (r % 32)) % 32
def bankAffine3r32 (r c : Nat) : Nat := (c + 3 * r) % 32
def bankRol1_32 (r c : Nat) : Nat := (c + rol5 1 r) % 32
def bankRol2_32 (r c : Nat) : Nat := (c + rol5 2 r) % 32
def bankRol3_32 (r c : Nat) : Nat := (c + rol5 3 r) % 32

/-- Exact bank-conflict count of a 32-element lookup `f : Nat -> Nat` on 32 banks. -/
def countHits32 (f : Nat → Nat) (target : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => (if f n == target then 1 else 0) + countHits32 f target n

def maxRange (g : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => max (maxRange g n) (g n)

def maxFiber32 (f : Nat → Nat) : Nat :=
  maxRange (fun b => countHits32 f b 32) 32

def maxOver32 (g : Nat → Nat) : Nat :=
  maxRange g 32

def maxOver32x32 (g : Nat → Nat → Nat) : Nat :=
  maxOver32 (fun r0 => maxOver32 (fun c0 => g r0 c0))

def profile6 (bank : Nat → Nat → Nat) : Nat × Nat × Nat × Nat × Nat × Nat :=
  let rowC  := maxOver32 (fun r => maxFiber32 (fun c => bank r c))
  let colC  := maxOver32 (fun c => maxFiber32 (fun r => bank r c))
  let diagC := maxOver32 (fun d => maxFiber32 (fun r => bank r ((r + 32 - d) % 32)))
  let antiC := maxOver32 (fun s => maxFiber32 (fun r => bank r ((s + 32 - r) % 32)))
  let t8x4  := maxOver32x32 (fun r0 c0 => maxFiber32 (fun t => bank ((r0 + t / 4) % 32) ((c0 + t % 4) % 32)))
  let t4x8  := maxOver32x32 (fun r0 c0 => maxFiber32 (fun t => bank ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)))
  (rowC, colC, diagC, antiC, t8x4, t4x8)

private theorem maxRange_le_iff {g : Nat → Nat} {n B : Nat} :
    maxRange g n ≤ B ↔ ∀ i, i < n → g i ≤ B := by
  induction n with
  | zero =>
    simp [maxRange]
  | succ n ih =>
    simp only [maxRange, Nat.max_le, ih]
    constructor
    · intro ⟨h1, h2⟩ i hi
      by_cases h : i < n
      · exact h1 i h
      · have : i = n := by omega
        subst this; exact h2
    · intro h
      exact ⟨fun i hi => h i (by omega), h n (by omega)⟩

private theorem le_maxRange {g : Nat → Nat} {n i : Nat} (hi : i < n) :
    g i ≤ maxRange g n := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [maxRange]
    by_cases h : i < n
    · exact Nat.le_trans (ih h) (Nat.le_max_left _ _)
    · have : i = n := by omega
      subst this; exact Nat.le_max_right _ _

private theorem maxRange_congr {f g : Nat → Nat} {n : Nat} (h : ∀ i, i < n → f i = g i) :
    maxRange f n = maxRange g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [maxRange]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

private theorem maxRange_const (v : Nat) : ∀ n, n ≥ 1 → maxRange (fun _ => v) n = v
  | 0, h => by omega
  | 1, _ => by simp [maxRange]
  | n + 2, _ => by
    change max (maxRange (fun _ => v) (n + 1)) v = v
    rw [maxRange_const v (n + 1) (by omega), Nat.max_self]

private theorem maxOver32_const (v : Nat) : maxOver32 (fun _ => v) = v :=
  maxRange_const v 32 (by omega)

private theorem maxOver32_congr {f g : Nat → Nat} (h : ∀ i, i < 32 → f i = g i) :
    maxOver32 f = maxOver32 g :=
  maxRange_congr h

private theorem countHits32_congr {f g : Nat → Nat} {b n : Nat}
    (h : ∀ i, i < n → f i = g i) : countHits32 f b n = countHits32 g b n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [countHits32, h n (by omega), ih (fun i hi => h i (by omega))]

private theorem countHits32_le (f : Nat → Nat) (b : Nat) : ∀ n, countHits32 f b n ≤ n
  | 0 => Nat.le_refl 0
  | n + 1 => by
    simp only [countHits32]
    have ih := countHits32_le f b n
    by_cases h : (f n == b) = true <;> simp [h] <;> omega

private theorem countHits32_mod_shift (f : Nat → Nat) (c0 b : Nat) (hb : b < 32) :
    ∀ n, countHits32 (fun t => (f t + c0) % 32) b n =
         countHits32 (fun t => f t % 32) ((b + 32 - c0 % 32) % 32) n
  | 0 => rfl
  | n + 1 => by
    simp only [countHits32]
    have hbit : (((f n + c0) % 32 == b) : Bool) = ((f n % 32 == (b + 32 - c0 % 32) % 32) : Bool) := by
      apply Bool.eq_iff_iff.mpr
      simp only [beq_iff_eq]
      omega
    rw [hbit, countHits32_mod_shift f c0 b hb n]

private theorem maxFiber32_congr {f g : Nat → Nat} (h : ∀ t, t < 32 → f t = g t) :
    maxFiber32 f = maxFiber32 g := by
  apply maxRange_congr
  intro b _
  exact countHits32_congr h

private theorem maxFiber32_mod_shift (f : Nat → Nat) (c0 : Nat) :
    maxFiber32 (fun t => (f t + c0) % 32) = maxFiber32 (fun t => f t % 32) := by
  apply Nat.le_antisymm
  · rw [maxFiber32, maxRange_le_iff]
    intro b hb
    rw [countHits32_mod_shift f c0 b hb 32]
    exact le_maxRange (g := fun x => countHits32 (fun t => f t % 32) x 32) (n := 32) (Nat.mod_lt _ (by omega))
  · rw [maxFiber32, maxRange_le_iff]
    intro b hb
    let b' := (b + c0) % 32
    have hb' : b' < 32 := Nat.mod_lt _ (by omega)
    have hback : (b' + 32 - c0 % 32) % 32 = b := by simp only [b']; omega
    have heq := countHits32_mod_shift f c0 b' hb' 32
    rw [hback] at heq
    rw [← heq]
    exact le_maxRange (g := fun x => countHits32 (fun t => (f t + c0) % 32) x 32) (n := 32) hb'

private theorem maxFiber32_additive_shift (g : Nat → Nat) (c0 : Nat) :
    maxFiber32 (fun t => (c0 + g t) % 32) = maxFiber32 (fun t => g t % 32) := by
  have h : maxFiber32 (fun t => (c0 + g t) % 32) = maxFiber32 (fun t => (g t + c0) % 32) :=
    maxFiber32_congr (fun t _ => by rw [Nat.add_comm])
  rw [h, maxFiber32_mod_shift]

private theorem additive_profile_reduce (phi : Nat → Nat) :
    let bank := fun r c => (c + phi r) % 32
    profile6 bank =
      (maxFiber32 (fun c => c % 32),
       maxFiber32 (fun r => phi r % 32),
       maxFiber32 (fun r => (r + phi r) % 32),
       maxFiber32 (fun r => (32 - r + phi r) % 32),
       maxOver32 (fun r0 => maxFiber32 (fun t => (t % 4 + phi ((r0 + t / 4) % 32)) % 32)),
       maxOver32 (fun r0 => maxFiber32 (fun t => (t % 8 + phi ((r0 + t / 8) % 32)) % 32))) := by
  dsimp only [profile6, maxOver32x32]
  have hrow : maxOver32 (fun r => maxFiber32 (fun c => (c + phi r) % 32)) =
              maxFiber32 (fun c => c % 32) := by
    rw [maxOver32_congr (fun r _ => maxFiber32_mod_shift (fun c => c) (phi r)), maxOver32_const]
  have hcol : maxOver32 (fun c => maxFiber32 (fun r => (c + phi r) % 32)) =
              maxFiber32 (fun r => phi r % 32) := by
    rw [maxOver32_congr (fun c _ => maxFiber32_additive_shift phi c), maxOver32_const]
  have hdiag : maxOver32 (fun d => maxFiber32 (fun r => ((r + 32 - d) % 32 + phi r) % 32)) =
               maxFiber32 (fun r => (r + phi r) % 32) := by
    have hstep : ∀ d, d < 32 →
        maxFiber32 (fun r => ((r + 32 - d) % 32 + phi r) % 32) =
        maxFiber32 (fun r => (r + phi r) % 32) := by
      intro d hd
      have h1 : maxFiber32 (fun r => ((r + 32 - d) % 32 + phi r) % 32) =
                maxFiber32 (fun r => ((r + phi r) + (32 - d)) % 32) := by
        apply maxFiber32_congr; intro r _
        have : ((r + 32 - d) % 32 + phi r) % 32 = (r + 32 - d + phi r) % 32 := by
          rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
        rw [this]; exact congrArg (· % 32) (by omega)
      rw [h1, maxFiber32_mod_shift]
    rw [maxOver32_congr hstep, maxOver32_const]
  have hanti : maxOver32 (fun s => maxFiber32 (fun r => ((s + 32 - r) % 32 + phi r) % 32)) =
               maxFiber32 (fun r => (32 - r + phi r) % 32) := by
    have hstep : ∀ s, s < 32 →
        maxFiber32 (fun r => ((s + 32 - r) % 32 + phi r) % 32) =
        maxFiber32 (fun r => (32 - r + phi r) % 32) := by
      intro s _
      have h1 : maxFiber32 (fun r => ((s + 32 - r) % 32 + phi r) % 32) =
                maxFiber32 (fun r => ((32 - r + phi r) + s) % 32) := by
        apply maxFiber32_congr; intro r hr
        have : ((s + 32 - r) % 32 + phi r) % 32 = (s + 32 - r + phi r) % 32 := by
          rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
        rw [this]; exact congrArg (· % 32) (by omega)
      rw [h1, maxFiber32_mod_shift]
    rw [maxOver32_congr hstep, maxOver32_const]
  have h84 : maxOver32 (fun r0 => maxOver32 (fun c0 =>
      maxFiber32 (fun t => ((c0 + t % 4) % 32 + phi ((r0 + t / 4) % 32)) % 32))) =
      maxOver32 (fun r0 => maxFiber32 (fun t => (t % 4 + phi ((r0 + t / 4) % 32)) % 32)) := by
    apply maxOver32_congr; intro r0 _
    have hstep : ∀ c0, c0 < 32 →
        maxFiber32 (fun t => ((c0 + t % 4) % 32 + phi ((r0 + t / 4) % 32)) % 32) =
        maxFiber32 (fun t => (t % 4 + phi ((r0 + t / 4) % 32)) % 32) := by
      intro c0 _
      have h1 : maxFiber32 (fun t => ((c0 + t % 4) % 32 + phi ((r0 + t / 4) % 32)) % 32) =
                maxFiber32 (fun t => ((t % 4 + phi ((r0 + t / 4) % 32)) + c0) % 32) := by
        apply maxFiber32_congr; intro t _
        have : ((c0 + t % 4) % 32 + phi ((r0 + t / 4) % 32)) % 32 =
               (c0 + t % 4 + phi ((r0 + t / 4) % 32)) % 32 := by
          rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
        rw [this]; exact congrArg (· % 32) (by omega)
      rw [h1, maxFiber32_mod_shift]
    rw [maxOver32_congr hstep, maxOver32_const]
  have h48 : maxOver32 (fun r0 => maxOver32 (fun c0 =>
      maxFiber32 (fun t => ((c0 + t % 8) % 32 + phi ((r0 + t / 8) % 32)) % 32))) =
      maxOver32 (fun r0 => maxFiber32 (fun t => (t % 8 + phi ((r0 + t / 8) % 32)) % 32)) := by
    apply maxOver32_congr; intro r0 _
    have hstep : ∀ c0, c0 < 32 →
        maxFiber32 (fun t => ((c0 + t % 8) % 32 + phi ((r0 + t / 8) % 32)) % 32) =
        maxFiber32 (fun t => (t % 8 + phi ((r0 + t / 8) % 32)) % 32) := by
      intro c0 _
      have h1 : maxFiber32 (fun t => ((c0 + t % 8) % 32 + phi ((r0 + t / 8) % 32)) % 32) =
                maxFiber32 (fun t => ((t % 8 + phi ((r0 + t / 8) % 32)) + c0) % 32) := by
        apply maxFiber32_congr; intro t _
        have : ((c0 + t % 8) % 32 + phi ((r0 + t / 8) % 32)) % 32 =
               (c0 + t % 8 + phi ((r0 + t / 8) % 32)) % 32 := by
          rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
        rw [this]; exact congrArg (· % 32) (by omega)
      rw [h1, maxFiber32_mod_shift]
    rw [maxOver32_congr hstep, maxOver32_const]
  rw [hrow, hcol, hdiag, hanti, h84, h48]

private theorem xor32_right_inj (a b c : Nat) (ha : a < 32) (hb : b < 32) (_hc : c < 32)
    (h : (a ^^^ c) % 32 = (b ^^^ c) % 32) : a = b := by
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < 5
  · have hmod := congrArg (fun x => Nat.testBit x i) h
    have h1 : Nat.testBit ((a ^^^ c) % 32) i = (Nat.testBit a i ^^ Nat.testBit c i) := by
      change Nat.testBit ((a ^^^ c) % 2 ^ 5) i = _
      rw [Nat.testBit_mod_two_pow, decide_eq_true hi, Bool.true_and, Nat.testBit_xor]
    have h2 : Nat.testBit ((b ^^^ c) % 32) i = (Nat.testBit b i ^^ Nat.testBit c i) := by
      change Nat.testBit ((b ^^^ c) % 2 ^ 5) i = _
      rw [Nat.testBit_mod_two_pow, decide_eq_true hi, Bool.true_and, Nat.testBit_xor]
    rw [h1, h2] at hmod
    cases hA : Nat.testBit a i <;> cases hB : Nat.testBit b i <;> cases hC : Nat.testBit c i <;> simp_all
  · have hge : 5 ≤ i := by omega
    have hpow : 32 ≤ 2 ^ i := by
      have : 2 ^ 5 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) hge
      omega
    rw [Nat.testBit_lt_two_pow (by omega : a < 2 ^ i), Nat.testBit_lt_two_pow (by omega : b < 2 ^ i)]

private theorem xor32_left_inj (a b c : Nat) (ha : a < 32) (hb : b < 32) (hc : c < 32)
    (h : (c ^^^ a) % 32 = (c ^^^ b) % 32) : a = b := by
  rw [Nat.xor_comm c a, Nat.xor_comm c b] at h
  exact xor32_right_inj a b c ha hb hc h

private theorem countHits32_le_one_of_inj {f : Nat → Nat} {b n : Nat}
    (hinj : ∀ i j, i < n → j < n → f i = b → f j = b → i = j) :
    countHits32 f b n ≤ 1 := by
  induction n with
  | zero => exact Nat.zero_le 1
  | succ n ih =>
    simp only [countHits32]
    by_cases hlast : f n = b
    · have hzero : ∀ m, m ≤ n → countHits32 f b m = 0 := by
        intro m hm
        induction m with
        | zero => rfl
        | succ m ihm =>
          simp only [countHits32]
          have hne : f m ≠ b := fun hmb => by
            have := hinj m n (by omega) (by omega) hmb hlast; omega
          have hbf : (f m == b) = false := beq_false_of_ne hne
          rw [hbf, ihm (by omega)]; rfl
      have hbt : (f n == b) = true := beq_iff_eq.mpr hlast
      rw [hbt, hzero n (Nat.le_refl n)]; simp
    · have hbf : (f n == b) = false := beq_false_of_ne hlast
      rw [hbf]; simp only [Bool.false_eq_true, ite_false, Nat.zero_add]
      exact ih (fun i j hi hj => hinj i j (by omega) (by omega))

private theorem countHits32_add_split (f : Nat → Nat) (b : Nat) :
    ∀ n m, countHits32 f b (n + m) = countHits32 f b n + countHits32 (fun i => f (n + i)) b m
  | n, 0 => by simp [countHits32]
  | n, m + 1 => by
    have hrew : n + (m + 1) = (n + m) + 1 := by omega
    rw [hrew]
    simp only [countHits32]
    rw [countHits32_add_split f b n m]
    omega

private theorem countHits32_mod4_split (f : Nat → Nat) (b : Nat) :
    ∀ q, countHits32 f b (4 * q) =
      countHits32 (fun i => f (4 * i)) b q +
      countHits32 (fun i => f (4 * i + 1)) b q +
      countHits32 (fun i => f (4 * i + 2)) b q +
      countHits32 (fun i => f (4 * i + 3)) b q
  | 0 => rfl
  | q + 1 => by
    have h4 : 4 * (q + 1) = 4 * q + 4 := by omega
    rw [h4, countHits32_add_split f b (4 * q) 4, countHits32_mod4_split f b q]
    simp only [countHits32, Nat.add_zero]
    omega

private theorem xor_t8x4_le_4 (r0 c0 : Nat) :
    maxFiber32 (fun t => bankXor32 ((r0 + t / 4) % 32) ((c0 + t % 4) % 32)) ≤ 4 := by
  rw [maxFiber32, maxRange_le_iff]
  intro b _
  have hsplit := countHits32_mod4_split (fun t => bankXor32 ((r0 + t / 4) % 32) ((c0 + t % 4) % 32)) b 8
  change countHits32 (fun t => bankXor32 ((r0 + t / 4) % 32) ((c0 + t % 4) % 32)) b (4 * 8) ≤ 4
  rw [hsplit]
  have hcol : ∀ dc, dc < 4 →
      countHits32 (fun i => bankXor32 ((r0 + (4 * i + dc) / 4) % 32) ((c0 + (4 * i + dc) % 4) % 32)) b 8 ≤ 1 := by
    intro dc hdc
    apply countHits32_le_one_of_inj
    intro i j hi hj h1 h2
    have hdi : (4 * i + dc) / 4 = i := by omega
    have hdj : (4 * j + dc) / 4 = j := by omega
    have hmi : (4 * i + dc) % 4 = dc := by omega
    have hmj : (4 * j + dc) % 4 = dc := by omega
    rw [hdi, hmi] at h1; rw [hdj, hmj] at h2
    simp only [bankXor32, Nat.mod_mod] at h1 h2
    have heq := xor32_left_inj ((r0 + i) % 32) ((r0 + j) % 32) ((c0 + dc) % 32)
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (by rw [h1, h2])
    omega
  have c0' := hcol 0 (by omega); simp only [Nat.add_zero] at c0'
  have c1' := hcol 1 (by omega)
  have c2' := hcol 2 (by omega)
  have c3' := hcol 3 (by omega)
  omega

private theorem xor_t4x8_le_4 (r0 c0 : Nat) :
    maxFiber32 (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)) ≤ 4 := by
  rw [maxFiber32, maxRange_le_iff]
  intro b _
  have hrow : ∀ q, q < 4 →
      countHits32 (fun i => bankXor32 ((r0 + (8 * q + i) / 8) % 32) ((c0 + (8 * q + i) % 8) % 32)) b 8 ≤ 1 := by
    intro q _
    apply countHits32_le_one_of_inj
    intro i j hi hj h1 h2
    have hdi : (8 * q + i) / 8 = q := by omega
    have hdj : (8 * q + j) / 8 = q := by omega
    have hmi : (8 * q + i) % 8 = i := by omega
    have hmj : (8 * q + j) % 8 = j := by omega
    rw [hdi, hmi] at h1; rw [hdj, hmj] at h2
    simp only [bankXor32, Nat.mod_mod] at h1 h2
    have heq := xor32_right_inj ((c0 + i) % 32) ((c0 + j) % 32) ((r0 + q) % 32)
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (by rw [h1, h2])
    omega
  have s1 := countHits32_add_split (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)) b 24 8
  have s2 := countHits32_add_split (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)) b 16 8
  have s3 := countHits32_add_split (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)) b 8 8
  have r0' := hrow 0 (by omega); simp only [Nat.mul_zero, Nat.zero_add] at r0'
  have r1' := hrow 1 (by omega); simp only [Nat.mul_one] at r1'
  have r2' : countHits32 (fun i => bankXor32 ((r0 + (16 + i) / 8) % 32) ((c0 + (16 + i) % 8) % 32)) b 8 ≤ 1 := hrow 2 (by omega)
  have r3' : countHits32 (fun i => bankXor32 ((r0 + (24 + i) / 8) % 32) ((c0 + (24 + i) % 8) % 32)) b 8 ≤ 1 := hrow 3 (by omega)
  change countHits32 (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)) b (24 + 8) ≤ 4
  rw [s1]
  change countHits32 (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)) b (16 + 8) + _ ≤ 4
  rw [s2]
  change countHits32 (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)) b (8 + 8) + _ + _ ≤ 4
  rw [s3]
  omega

/-- T16: `rol5 2` and `rol5 3` are exact bijections on `0..31` (mutual inverses!),
    and arithmetic `rol5` equals bitwise `((r <<< s) ||| (r >>> (5 - s))) % 32` for `s = 1, 2, 3`. -/
theorem rol5_2_3_mutual_inverses :
    (∀ r : Fin 32, rol5 3 (rol5 2 r.val) = r.val ∧ rol5 2 (rol5 3 r.val) = r.val) ∧
    (∀ r : Fin 32,
      rol5 1 r.val = (((r.val <<< 1) ||| (r.val >>> 4)) % 32) ∧
      rol5 2 r.val = (((r.val <<< 2) ||| (r.val >>> 3)) % 32) ∧
      rol5 3 r.val = (((r.val <<< 3) ||| (r.val >>> 2)) % 32)) := by
  decide

/-- T17: Exact 6-pattern SM_86 profile of unswizzled `c` = `(1, 32, 1, 1, 8, 4)`. -/
theorem sram32_none_profile :
    profile6 bankNone32 = (1, 32, 1, 1, 8, 4) := by
  have heq : bankNone32 = fun r c => (c + 0) % 32 := by funext r c; simp [bankNone32]
  rw [heq, additive_profile_reduce (fun _ => 0)]
  rw [maxOver32_const, maxOver32_const]
  decide

private theorem one_le_maxFiber32 (f : Nat → Nat) (hf0 : f 0 < 32) :
    1 ≤ maxFiber32 f := by
  have h1 : 1 ≤ countHits32 f (f 0) 32 := by
    have hsplit := countHits32_add_split f (f 0) 1 31
    change 1 ≤ countHits32 f (f 0) (1 + 31)
    rw [hsplit]
    simp only [countHits32, beq_self_eq_true, ite_true]
    omega
  exact Nat.le_trans h1 (le_maxRange (g := fun b => countHits32 f b 32) (n := 32) hf0)

private theorem countHits32_const_hit (b : Nat) : ∀ n, countHits32 (fun _ => b) b n = n
  | 0 => rfl
  | n + 1 => by
    simp only [countHits32, beq_self_eq_true, ite_true, countHits32_const_hit b n]
    omega

private theorem maxOver32_eq_of_four_Fin8 {g : Nat → Nat} {B w : Nat}
    (hwlt : w < 32) (hw : g w = B)
    (h0 : ∀ i : Fin 8, g i.val ≤ B)
    (h1 : ∀ i : Fin 8, g (8 + i.val) ≤ B)
    (h2 : ∀ i : Fin 8, g (16 + i.val) ≤ B)
    (h3 : ∀ i : Fin 8, g (24 + i.val) ≤ B) :
    maxOver32 g = B := by
  apply Nat.le_antisymm
  · rw [maxOver32, maxRange_le_iff]
    intro r hr
    by_cases c0 : r < 8
    · exact h0 ⟨r, c0⟩
    · by_cases c1 : r < 16
      · have := h1 ⟨r - 8, by omega⟩
        simpa [(by omega : 8 + (r - 8) = r)] using this
      · by_cases c2 : r < 24
        · have := h2 ⟨r - 16, by omega⟩
          simpa [(by omega : 16 + (r - 16) = r)] using this
        · have := h3 ⟨r - 24, by omega⟩
          simpa [(by omega : 24 + (r - 24) = r)] using this
  · rw [← hw]
    exact le_maxRange (g := g) (n := 32) hwlt

/-- T18: Exact 6-pattern SM_86 profile of standard GPU XOR `c ^ r` = `(1, 1, 32, 32, 4, 4)`. -/
theorem sram32_xor_profile :
    profile6 bankXor32 = (1, 1, 32, 32, 4, 4) := by
  dsimp only [profile6, maxOver32x32]
  have hrow : maxOver32 (fun r => maxFiber32 (fun c => bankXor32 r c)) = 1 := by
    apply Nat.le_antisymm
    · rw [maxOver32, maxRange_le_iff]; intro r _
      rw [maxFiber32, maxRange_le_iff]; intro b _
      apply countHits32_le_one_of_inj; intro c1 c2 hc1 hc2 h1 h2
      simp only [bankXor32, Nat.mod_eq_of_lt hc1, Nat.mod_eq_of_lt hc2] at h1 h2
      exact xor32_right_inj c1 c2 (r % 32) hc1 hc2 (Nat.mod_lt _ (by omega)) (by rw [h1, h2])
    · have h0 : 1 ≤ maxFiber32 (fun c => bankXor32 0 c) :=
        one_le_maxFiber32 _ (Nat.mod_lt _ (by omega))
      exact Nat.le_trans h0 (le_maxRange (g := fun r => maxFiber32 (fun c => bankXor32 r c)) (n := 32) (i := 0) (by omega))
  have hcol : maxOver32 (fun c => maxFiber32 (fun r => bankXor32 r c)) = 1 := by
    apply Nat.le_antisymm
    · rw [maxOver32, maxRange_le_iff]; intro c _
      rw [maxFiber32, maxRange_le_iff]; intro b _
      apply countHits32_le_one_of_inj; intro r1 r2 hr1 hr2 h1 h2
      simp only [bankXor32, Nat.mod_eq_of_lt hr1, Nat.mod_eq_of_lt hr2] at h1 h2
      exact xor32_left_inj r1 r2 (c % 32) hr1 hr2 (Nat.mod_lt _ (by omega)) (by rw [h1, h2])
    · have h0 : 1 ≤ maxFiber32 (fun r => bankXor32 r 0) :=
        one_le_maxFiber32 _ (Nat.mod_lt _ (by omega))
      exact Nat.le_trans h0 (le_maxRange (g := fun c => maxFiber32 (fun r => bankXor32 r c)) (n := 32) (i := 0) (by omega))
  have hdiag : maxOver32 (fun d => maxFiber32 (fun r => bankXor32 r ((r + 32 - d) % 32))) = 32 := by
    apply Nat.le_antisymm
    · rw [maxOver32, maxRange_le_iff]; intro d _
      rw [maxFiber32, maxRange_le_iff]; intro b _
      exact countHits32_le _ _ 32
    · have hall0 : ∀ r, r < 32 → bankXor32 r ((r + 32 - 0) % 32) = 0 := by
        intro r hr
        simp only [bankXor32, Nat.sub_zero, Nat.add_mod_right, Nat.mod_eq_of_lt hr, Nat.xor_self]
      have hcnt : countHits32 (fun r => bankXor32 r ((r + 32 - 0) % 32)) 0 32 = 32 := by
        rw [countHits32_congr hall0, countHits32_const_hit]
      have hle : 32 ≤ maxFiber32 (fun r => bankXor32 r ((r + 32 - 0) % 32)) := by
        rw [← hcnt]
        exact le_maxRange (g := fun b => countHits32 (fun r => bankXor32 r ((r + 32 - 0) % 32)) b 32) (n := 32) (i := 0) (by omega)
      exact Nat.le_trans hle (le_maxRange (g := fun d => maxFiber32 (fun r => bankXor32 r ((r + 32 - d) % 32))) (n := 32) (i := 0) (by omega))
  have hanti : maxOver32 (fun s => maxFiber32 (fun r => bankXor32 r ((s + 32 - r) % 32))) = 32 := by
    apply Nat.le_antisymm
    · rw [maxOver32, maxRange_le_iff]; intro s _
      rw [maxFiber32, maxRange_le_iff]; intro b _
      exact countHits32_le _ _ 32
    · have hall31_fin : ∀ r : Fin 32, bankXor32 r.val ((31 + 32 - r.val) % 32) = 31 := by decide
      have hall31 : ∀ r, r < 32 → bankXor32 r ((31 + 32 - r) % 32) = 31 := fun r hr => hall31_fin ⟨r, hr⟩
      have hcnt : countHits32 (fun r => bankXor32 r ((31 + 32 - r) % 32)) 31 32 = 32 := by
        rw [countHits32_congr hall31, countHits32_const_hit]
      have hle : 32 ≤ maxFiber32 (fun r => bankXor32 r ((31 + 32 - r) % 32)) := by
        rw [← hcnt]
        exact le_maxRange (g := fun b => countHits32 (fun r => bankXor32 r ((31 + 32 - r) % 32)) b 32) (n := 32) (i := 31) (by omega)
      exact Nat.le_trans hle (le_maxRange (g := fun s => maxFiber32 (fun r => bankXor32 r ((s + 32 - r) % 32))) (n := 32) (i := 31) (by omega))
  have h84 : maxOver32 (fun r0 => maxOver32 (fun c0 =>
      maxFiber32 (fun t => bankXor32 ((r0 + t / 4) % 32) ((c0 + t % 4) % 32)))) = 4 := by
    apply Nat.le_antisymm
    · rw [maxOver32, maxRange_le_iff]; intro r0 _
      rw [maxOver32, maxRange_le_iff]; intro c0 _
      exact xor_t8x4_le_4 r0 c0
    · have hcnt : countHits32 (fun t => bankXor32 ((0 + t / 4) % 32) ((0 + t % 4) % 32)) 0 32 = 4 := by decide
      have hle : 4 ≤ maxFiber32 (fun t => bankXor32 ((0 + t / 4) % 32) ((0 + t % 4) % 32)) := by
        rw [← hcnt]
        exact le_maxRange (g := fun b => countHits32 (fun t => bankXor32 ((0 + t / 4) % 32) ((0 + t % 4) % 32)) b 32) (n := 32) (i := 0) (by omega)
      exact Nat.le_trans hle (Nat.le_trans
        (le_maxRange (g := fun c0 => maxFiber32 (fun t => bankXor32 ((0 + t / 4) % 32) ((c0 + t % 4) % 32))) (n := 32) (i := 0) (by omega))
        (le_maxRange (g := fun r0 => maxOver32 (fun c0 => maxFiber32 (fun t => bankXor32 ((r0 + t / 4) % 32) ((c0 + t % 4) % 32)))) (n := 32) (i := 0) (by omega)))
  have h48 : maxOver32 (fun r0 => maxOver32 (fun c0 =>
      maxFiber32 (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)))) = 4 := by
    apply Nat.le_antisymm
    · rw [maxOver32, maxRange_le_iff]; intro r0 _
      rw [maxOver32, maxRange_le_iff]; intro c0 _
      exact xor_t4x8_le_4 r0 c0
    · have hcnt : countHits32 (fun t => bankXor32 ((0 + t / 8) % 32) ((0 + t % 8) % 32)) 0 32 = 4 := by decide
      have hle : 4 ≤ maxFiber32 (fun t => bankXor32 ((0 + t / 8) % 32) ((0 + t % 8) % 32)) := by
        rw [← hcnt]
        exact le_maxRange (g := fun b => countHits32 (fun t => bankXor32 ((0 + t / 8) % 32) ((0 + t % 8) % 32)) b 32) (n := 32) (i := 0) (by omega)
      exact Nat.le_trans hle (Nat.le_trans
        (le_maxRange (g := fun c0 => maxFiber32 (fun t => bankXor32 ((0 + t / 8) % 32) ((c0 + t % 8) % 32))) (n := 32) (i := 0) (by omega))
        (le_maxRange (g := fun r0 => maxOver32 (fun c0 => maxFiber32 (fun t => bankXor32 ((r0 + t / 8) % 32) ((c0 + t % 8) % 32)))) (n := 32) (i := 0) (by omega)))
  rw [hrow, hcol, hdiag, hanti, h84, h48]

/-- T19: Exact 6-pattern SM_86 profile of al-Kishnawi affine `(c + 3*r) mod 32`
    = `(1, 1, 4, 2, 2, 3)`. -/
theorem sram32_affine_3r_profile :
    profile6 bankAffine3r32 = (1, 1, 4, 2, 2, 3) := by
  have heq : bankAffine3r32 = fun r c => (c + 3 * r) % 32 := rfl
  rw [heq, additive_profile_reduce (fun r => 3 * r)]
  have h84 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 4 + 3 * ((r0 + t / 4) % 32)) % 32)) =
             maxFiber32 (fun t => (t % 4 + 3 * (t / 4)) % 32) := by
    have hstep : ∀ r0, r0 < 32 →
        maxFiber32 (fun t => (t % 4 + 3 * ((r0 + t / 4) % 32)) % 32) =
        maxFiber32 (fun t => (t % 4 + 3 * (t / 4)) % 32) := by
      intro r0 _
      have h1 : maxFiber32 (fun t => (t % 4 + 3 * ((r0 + t / 4) % 32)) % 32) =
                maxFiber32 (fun t => ((t % 4 + 3 * (t / 4)) + 3 * r0) % 32) := by
        apply maxFiber32_congr; intro t _
        have hmul : (3 * ((r0 + t / 4) % 32)) % 32 = (3 * (r0 + t / 4)) % 32 := by
          rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
        rw [Nat.add_mod, hmul, ← Nat.add_mod]; exact congrArg (· % 32) (by omega)
      rw [h1, maxFiber32_mod_shift]
    rw [maxOver32_congr hstep, maxOver32_const]
  have h48 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 8 + 3 * ((r0 + t / 8) % 32)) % 32)) =
             maxFiber32 (fun t => (t % 8 + 3 * (t / 8)) % 32) := by
    have hstep : ∀ r0, r0 < 32 →
        maxFiber32 (fun t => (t % 8 + 3 * ((r0 + t / 8) % 32)) % 32) =
        maxFiber32 (fun t => (t % 8 + 3 * (t / 8)) % 32) := by
      intro r0 _
      have h1 : maxFiber32 (fun t => (t % 8 + 3 * ((r0 + t / 8) % 32)) % 32) =
                maxFiber32 (fun t => ((t % 8 + 3 * (t / 8)) + 3 * r0) % 32) := by
        apply maxFiber32_congr; intro t _
        have hmul : (3 * ((r0 + t / 8) % 32)) % 32 = (3 * (r0 + t / 8)) % 32 := by
          rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
        rw [Nat.add_mod, hmul, ← Nat.add_mod]; exact congrArg (· % 32) (by omega)
      rw [h1, maxFiber32_mod_shift]
    rw [maxOver32_congr hstep, maxOver32_const]
  rw [h84, h48]
  decide

/-- T20: Exact 6-pattern SM_86 profile of `(c + rol5(r, 1)) mod 32` = `(1, 1, 2, 2, 3, 4)`. -/
theorem sram32_rol1_profile :
    profile6 bankRol1_32 = (1, 1, 2, 2, 3, 4) := by
  have heq : bankRol1_32 = fun r c => (c + rol5 1 r) % 32 := rfl
  rw [heq, additive_profile_reduce (rol5 1)]
  have h1 : maxFiber32 (fun c => c % 32) = 1 := by decide
  have h2 : maxFiber32 (fun r => rol5 1 r % 32) = 1 := by decide
  have h3 : maxFiber32 (fun r => (r + rol5 1 r) % 32) = 2 := by decide
  have h4 : maxFiber32 (fun r => (32 - r + rol5 1 r) % 32) = 2 := by decide
  have h5 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 4 + rol5 1 ((r0 + t / 4) % 32)) % 32)) = 3 :=
    maxOver32_eq_of_four_Fin8 (w := 25) (by omega) (by decide) (by decide) (by decide) (by decide) (by decide)
  have h6 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 8 + rol5 1 ((r0 + t / 8) % 32)) % 32)) = 4 :=
    maxOver32_eq_of_four_Fin8 (w := 0) (by omega) (by decide) (by decide) (by decide) (by decide) (by decide)
  rw [h1, h2, h3, h4, h5, h6]

/-- T21: STRICT PARETO DOMINANCE OF `(c + rol5(r, 2)) mod 32` ON NVIDIA 32-BANK SRAM:
    Profile `(1, 1, 2, 2, 2, 3)` strictly dominates BOTH standard GPU XOR
    `(1, 1, 32, 32, 4, 4)` (16x on both diagonals, 2x on 8x4, 4/3x on 4x8) AND
    al-Kishnawi affine `(c + 3*r) mod 32` `(1, 1, 4, 2, 2, 3)` (2x better on
    worst diagonal while matching all 5 remaining axes!). -/
theorem sram32_rol2_strict_pareto_dominance :
    profile6 bankRol2_32 = (1, 1, 2, 2, 2, 3) ∧
    (1 ≤ 1 ∧ 1 ≤ 1 ∧ 2 < 32 ∧ 2 < 32 ∧ 2 < 4 ∧ 3 < 4) ∧
    (1 ≤ 1 ∧ 1 ≤ 1 ∧ 2 < 4 ∧ 2 ≤ 2 ∧ 2 ≤ 2 ∧ 3 ≤ 3) := by
  have hprof : profile6 bankRol2_32 = (1, 1, 2, 2, 2, 3) := by
    have heq : bankRol2_32 = fun r c => (c + rol5 2 r) % 32 := rfl
    rw [heq, additive_profile_reduce (rol5 2)]
    have h1 : maxFiber32 (fun c => c % 32) = 1 := by decide
    have h2 : maxFiber32 (fun r => rol5 2 r % 32) = 1 := by decide
    have h3 : maxFiber32 (fun r => (r + rol5 2 r) % 32) = 2 := by decide
    have h4 : maxFiber32 (fun r => (32 - r + rol5 2 r) % 32) = 2 := by decide
    have h5 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 4 + rol5 2 ((r0 + t / 4) % 32)) % 32)) = 2 :=
      maxOver32_eq_of_four_Fin8 (w := 1) (by omega) (by decide) (by decide) (by decide) (by decide) (by decide)
    have h6 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 8 + rol5 2 ((r0 + t / 8) % 32)) % 32)) = 3 :=
      maxOver32_eq_of_four_Fin8 (w := 29) (by omega) (by decide) (by decide) (by decide) (by decide) (by decide)
    rw [h1, h2, h3, h4, h5, h6]
  exact ⟨hprof, by decide, by decide⟩

/-- T22: Exact transpose dual `(c + rol5(r, 3)) mod 32` = `(1, 1, 2, 2, 3, 2)`. -/
theorem sram32_rol3_transpose_dual :
    profile6 bankRol3_32 = (1, 1, 2, 2, 3, 2) := by
  have heq : bankRol3_32 = fun r c => (c + rol5 3 r) % 32 := rfl
  rw [heq, additive_profile_reduce (rol5 3)]
  have h1 : maxFiber32 (fun c => c % 32) = 1 := by decide
  have h2 : maxFiber32 (fun r => rol5 3 r % 32) = 1 := by decide
  have h3 : maxFiber32 (fun r => (r + rol5 3 r) % 32) = 2 := by decide
  have h4 : maxFiber32 (fun r => (32 - r + rol5 3 r) % 32) = 2 := by decide
  have h5 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 4 + rol5 3 ((r0 + t / 4) % 32)) % 32)) = 3 :=
    maxOver32_eq_of_four_Fin8 (w := 25) (by omega) (by decide) (by decide) (by decide) (by decide) (by decide)
  have h6 : maxOver32 (fun r0 => maxFiber32 (fun t => (t % 8 + rol5 3 ((r0 + t / 8) % 32)) % 32)) = 2 :=
    maxOver32_eq_of_four_Fin8 (w := 1) (by omega) (by decide) (by decide) (by decide) (by decide) (by decide)
  rw [h1, h2, h3, h4, h5, h6]

/-- T23: Aligned 8x4 warp-tile conflict freedom (1-way!) for `(c + rol5(r, 2)) mod 32`:
    for EVERY 8-row-aligned block `r0 in {0, 8, 16, 24}` and EVERY `c0 < 32`,
    an 8x4 tile load hits all 32 banks with ZERO bank conflicts (1-way), strictly
    beating both GPU XOR (4-way) and affine `(c + 3*r)` (2-way)! -/
theorem sram32_rol2_aligned_8x4_1way (q c0 : Nat) (hq : q < 4) :
    maxFiber32 (fun t => bankRol2_32 ((8 * q + t / 4) % 32) ((c0 + t % 4) % 32)) = 1 := by
  have hshift : maxFiber32 (fun t => bankRol2_32 ((8 * q + t / 4) % 32) ((c0 + t % 4) % 32)) =
                maxFiber32 (fun t => (t % 4 + rol5 2 ((8 * q + t / 4) % 32)) % 32) := by
    have h1 : maxFiber32 (fun t => bankRol2_32 ((8 * q + t / 4) % 32) ((c0 + t % 4) % 32)) =
              maxFiber32 (fun t => ((t % 4 + rol5 2 ((8 * q + t / 4) % 32)) + c0) % 32) := by
      apply maxFiber32_congr; intro t _
      simp only [bankRol2_32]
      have : ((c0 + t % 4) % 32 + rol5 2 ((8 * q + t / 4) % 32)) % 32 =
             (c0 + t % 4 + rol5 2 ((8 * q + t / 4) % 32)) % 32 := by
        rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
      rw [this]; exact congrArg (· % 32) (by omega)
    rw [h1, maxFiber32_mod_shift]
  rw [hshift]
  have hall : ∀ q' : Fin 4, maxFiber32 (fun t => (t % 4 + rol5 2 ((8 * q'.val + t / 4) % 32)) % 32) = 1 := by
    decide
  exact hall ⟨q, hq⟩

/-- T24: Aligned 4x8 warp-tile conflict freedom (1-way!) for `(c + rol5(r, 3)) mod 32`:
    for EVERY 4-row-aligned block `r0 = 4*q` (`q < 8`) and EVERY `c0 < 32`,
    a 4x8 tile load hits all 32 banks with ZERO bank conflicts (1-way)! -/
theorem sram32_rol3_aligned_4x8_1way (q c0 : Nat) (hq : q < 8) :
    maxFiber32 (fun t => bankRol3_32 ((4 * q + t / 8) % 32) ((c0 + t % 8) % 32)) = 1 := by
  have hshift : maxFiber32 (fun t => bankRol3_32 ((4 * q + t / 8) % 32) ((c0 + t % 8) % 32)) =
                maxFiber32 (fun t => (t % 8 + rol5 3 ((4 * q + t / 8) % 32)) % 32) := by
    have h1 : maxFiber32 (fun t => bankRol3_32 ((4 * q + t / 8) % 32) ((c0 + t % 8) % 32)) =
              maxFiber32 (fun t => ((t % 8 + rol5 3 ((4 * q + t / 8) % 32)) + c0) % 32) := by
      apply maxFiber32_congr; intro t _
      simp only [bankRol3_32]
      have : ((c0 + t % 8) % 32 + rol5 3 ((4 * q + t / 8) % 32)) % 32 =
             (c0 + t % 8 + rol5 3 ((4 * q + t / 8) % 32)) % 32 := by
        rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
      rw [this]; exact congrArg (· % 32) (by omega)
    rw [h1, maxFiber32_mod_shift]
  rw [hshift]
  have hall : ∀ q' : Fin 8, maxFiber32 (fun t => (t % 8 + rol5 3 ((4 * q'.val + t / 8) % 32)) % 32) = 1 := by
    decide
  exact hall ⟨q, hq⟩

end RolKSwizzleOptimalityCore
