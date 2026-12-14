/-
SPDX-License-Identifier: Apache-2.0
Selected integer identities adapted from the Wave 1 e8-wishart-strataflux
Algebra.lean (PCWSCCompositionCert.lean). In this Lean release, even the
ordinary Init proof of Int.add_assoc has a transitive propext dependency.
Use formal differences of naturals to prove the ring laws we need.
-/
namespace E8Gemv

def D (p n : Nat) : Int := Int.subNatNat p n

theorem nat_mul_assoc_af (a b c : Nat) : (a * b) * c = a * (b * c) := by
  induction c with
  | zero => rfl
  | succ c ih => rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_add, ih]

theorem nat_add_sub_cancel_af (a b : Nat) : a + b - b = a := by
  induction b with
  | zero => rfl
  | succ b ih => rw [Nat.add_succ, Nat.succ_sub_succ_eq_sub, ih]

theorem nat_add_mid_swap (k b l : Nat) : k + (b + l) = b + (k + l) := by
  rw [← Nat.add_assoc k b l, Nat.add_comm k b, Nat.add_assoc b k l]

theorem nat_add_four_swap (a k b l : Nat) : (a + k) + (b + l) = (a + b) + (k + l) := by
  rw [Nat.add_assoc a k (b + l), nat_add_mid_swap k b l, ← Nat.add_assoc a b (k + l)]

theorem nat_add_mul_af (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add c a b, Nat.mul_comm c a, Nat.mul_comm c b]

theorem d_pos (p : Nat) : D p 0 = Int.ofNat p := by
  unfold D Int.subNatNat
  rw [Nat.zero_sub]
  rfl

theorem d_succ_succ (p n : Nat) : D (p + 1) (n + 1) = D p n := by
  unfold D Int.subNatNat
  rw [Nat.succ_sub_succ_eq_sub, Nat.succ_sub_succ_eq_sub]

theorem d_add_add (p n k : Nat) : D (p + k) (n + k) = D p n := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Nat.add_succ p k, Nat.add_succ n k, d_succ_succ, ih]

theorem d_pos_shift (a c : Nat) : D (a + c) c = Int.ofNat a := by
  have h := d_add_add a 0 c
  rw [Nat.zero_add c] at h
  exact h.trans (d_pos a)

theorem d_neg_ofNat (n : Nat) : Int.negOfNat n = D 0 n := by
  cases n with
  | zero => rfl
  | succ _ => rfl

theorem d_neg_shift (a c : Nat) : D c (a + c) = Int.negOfNat a := by
  have h := d_add_add 0 a c
  rw [Nat.zero_add c] at h
  exact h.trans (d_neg_ofNat a).symm

theorem d_self_zero (p : Nat) : D p p = 0 := by
  have h := d_pos_shift 0 p
  rw [Nat.zero_add p] at h
  exact h

theorem pos_add_neg_d (a b : Nat) : Int.ofNat a + Int.negOfNat b = D a b := by
  cases b with
  | zero => exact (d_pos a).symm
  | succ _ => rfl

theorem neg_add_pos_d (a b : Nat) : Int.negOfNat a + Int.ofNat b = D b a := by
  cases a with
  | zero =>
      calc Int.negOfNat 0 + Int.ofNat b = Int.ofNat (0 + b) := rfl
        _ = Int.ofNat b := congrArg Int.ofNat (Nat.zero_add b)
        _ = D b 0 := (d_pos b).symm
  | succ _ => rfl

theorem neg_add_neg_d (a b : Nat) : Int.negOfNat a + Int.negOfNat b = D 0 (a + b) := by
  calc Int.negOfNat a + Int.negOfNat b = Int.negOfNat (a + b) := Int.negOfNat_add a b
    _ = D 0 (a + b) := d_neg_ofNat (a + b)

theorem d_decomp (p n : Nat) :
    (∃ a k, p = a + k ∧ n = k) ∨ (∃ b k, p = k ∧ n = b + k) := by
  induction p generalizing n with
  | zero => exact Or.inr ⟨n, 0, rfl, rfl⟩
  | succ p ih =>
      cases n with
      | zero => exact Or.inl ⟨p + 1, 0, rfl, rfl⟩
      | succ n =>
          cases ih n with
          | inl hp =>
              rcases hp with ⟨a, k, h1, h2⟩
              exact Or.inl ⟨a, k + 1, congrArg Nat.succ h1, congrArg Nat.succ h2⟩
          | inr hn =>
              rcases hn with ⟨b, k, h1, h2⟩
              exact Or.inr ⟨b, k + 1, congrArg Nat.succ h1, congrArg Nat.succ h2⟩

theorem d_add (p n r s : Nat) : D p n + D r s = D (p + r) (n + s) := by
  cases d_decomp p n with
  | inl hp =>
      rcases hp with ⟨a, k, hpk, hnk⟩
      cases d_decomp r s with
      | inl hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_pos_shift a k, d_pos_shift b l]
          symm
          calc D ((a + k) + (b + l)) (k + l)
              = D ((a + b) + (k + l)) (k + l) := by rw [nat_add_four_swap a k b l]
            _ = Int.ofNat (a + b) := d_pos_shift (a + b) (k + l)
            _ = Int.ofNat a + Int.ofNat b := rfl
      | inr hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_pos_shift a k, d_neg_shift b l, pos_add_neg_d a b]
          symm
          calc D ((a + k) + l) (k + (b + l))
              = D (a + (k + l)) (b + (k + l)) := by
                  rw [Nat.add_assoc a k l, nat_add_mid_swap k b l]
            _ = D a b := d_add_add a b (k + l)
  | inr hp =>
      rcases hp with ⟨a, k, hpk, hnk⟩
      cases d_decomp r s with
      | inl hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_neg_shift a k, d_pos_shift b l, neg_add_pos_d a b]
          symm
          calc D (k + (b + l)) ((a + k) + l)
              = D (b + (k + l)) (a + (k + l)) := by
                  rw [nat_add_mid_swap k b l, Nat.add_assoc a k l]
            _ = D b a := d_add_add b a (k + l)
      | inr hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_neg_shift a k, d_neg_shift b l, neg_add_neg_d a b]
          symm
          calc D (k + l) ((a + k) + (b + l))
              = D (k + l) ((a + b) + (k + l)) := by rw [nat_add_four_swap a k b l]
            _ = Int.negOfNat (a + b) := d_neg_shift (a + b) (k + l)
            _ = D 0 (a + b) := d_neg_ofNat (a + b)

theorem d_neg (p n : Nat) : -(D p n) = D n p := by
  cases d_decomp p n with
  | inl hp =>
      rcases hp with ⟨a, k, hpk, hnk⟩
      rw [hpk, hnk, d_pos_shift a k, d_neg_shift a k]
      rfl
  | inr hn =>
      rcases hn with ⟨b, k, hpk, hnk⟩
      rw [hpk, hnk, d_neg_shift b k, d_pos_shift b k]
      cases b with
      | zero => rfl
      | succ _ => rfl

theorem d_eq_of_cross {p n r s : Nat} (h : p + s = r + n) : D p n = D r s := by
  have h1 : D (p + s) (n + s) = D (r + n) (n + s) := congrArg (fun x => D x (n + s)) h
  rw [d_add_add p n s] at h1
  rw [Nat.add_comm n s, d_add_add r s n] at h1
  exact h1

theorem pos_mul_neg_d (a b : Nat) : Int.ofNat a * Int.negOfNat b = D 0 (a * b) := by
  cases b with
  | zero =>
      rw [Nat.mul_zero]
      rfl
  | succ b =>
      cases a with
      | zero =>
          show Int.negOfNat (0 * (b + 1)) = D 0 (0 * (b + 1))
          rw [Nat.zero_mul]
          rfl
      | succ a =>
          show Int.negOfNat ((a + 1) * (b + 1)) = D 0 ((a + 1) * (b + 1))
          exact d_neg_ofNat ((a + 1) * (b + 1))

theorem neg_mul_pos_d (a b : Nat) : Int.negOfNat a * Int.ofNat b = D 0 (a * b) := by
  cases a with
  | zero =>
      cases b with
      | zero => rfl
      | succ b =>
          have h0 : Int.ofNat 0 * Int.ofNat (b + 1) = Int.ofNat (0 * (b + 1)) := rfl
          show Int.ofNat 0 * Int.ofNat (b + 1) = D 0 (0 * (b + 1))
          rw [h0, Nat.zero_mul]
          rfl
  | succ a =>
      cases b with
      | zero =>
          rw [Nat.mul_zero]
          rfl
      | succ b =>
          show Int.negOfNat ((a + 1) * (b + 1)) = D 0 ((a + 1) * (b + 1))
          exact d_neg_ofNat ((a + 1) * (b + 1))

theorem neg_mul_neg_d (a b : Nat) : Int.negOfNat a * Int.negOfNat b = D (a * b) 0 := by
  cases a with
  | zero =>
      cases b with
      | zero => rfl
      | succ b =>
          have h0 : Int.ofNat 0 * Int.negSucc b = Int.negOfNat (0 * (b + 1)) := rfl
          show Int.ofNat 0 * Int.negSucc b = D (0 * (b + 1)) 0
          rw [h0, Nat.zero_mul]
          rfl
  | succ a =>
      cases b with
      | zero =>
          rw [Nat.mul_zero]
          rfl
      | succ b =>
          show Int.ofNat ((a + 1) * (b + 1)) = D ((a + 1) * (b + 1)) 0
          exact (d_pos ((a + 1) * (b + 1))).symm

theorem d_mul (p n r s : Nat) : D p n * D r s = D (p * r + n * s) (p * s + n * r) := by
  cases d_decomp p n with
  | inl hp =>
      rcases hp with ⟨a, k, hpk, hnk⟩
      cases d_decomp r s with
      | inl hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_pos_shift a k, d_pos_shift b l]
          have hmul : Int.ofNat a * Int.ofNat b = D (a * b) 0 := (d_pos (a * b)).symm
          rw [hmul]
          apply d_eq_of_cross
          have hL : (a + k) * l + k * (b + l) = (a * l + k * b) + (k * l + k * l) := by
            rw [nat_add_mul_af a k l, Nat.mul_add k b l, nat_add_four_swap (a * l) (k * l) (k * b) (k * l)]
          have hR : (a + k) * (b + l) + k * l = a * b + ((a * l + k * b) + (k * l + k * l)) := by
            rw [nat_add_mul_af a k (b + l), Nat.mul_add a b l, Nat.mul_add k b l]
            rw [Nat.add_assoc (a * b) (a * l) (k * b + k * l)]
            rw [Nat.add_assoc (a * b) (a * l + (k * b + k * l)) (k * l)]
            rw [← Nat.add_assoc (a * l) (k * b) (k * l)]
            rw [Nat.add_assoc (a * l + k * b) (k * l) (k * l)]
          rw [hL, hR, Nat.add_zero]
      | inr hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_pos_shift a k, d_neg_shift b l, pos_mul_neg_d a b]
          apply d_eq_of_cross
          have hL : (a + k) * (b + l) + k * l = a * b + ((a * l + k * b) + (k * l + k * l)) := by
            rw [nat_add_mul_af a k (b + l), Nat.mul_add a b l, Nat.mul_add k b l]
            rw [Nat.add_assoc (a * b) (a * l) (k * b + k * l)]
            rw [Nat.add_assoc (a * b) (a * l + (k * b + k * l)) (k * l)]
            rw [← Nat.add_assoc (a * l) (k * b) (k * l)]
            rw [Nat.add_assoc (a * l + k * b) (k * l) (k * l)]
          have hR : (a + k) * l + k * (b + l) = (a * l + k * b) + (k * l + k * l) := by
            rw [nat_add_mul_af a k l, Nat.mul_add k b l, nat_add_four_swap (a * l) (k * l) (k * b) (k * l)]
          rw [Nat.zero_add, hL, hR, Nat.add_comm ((a * l + k * b) + (k * l + k * l)) (a * b)]
  | inr hp =>
      rcases hp with ⟨a, k, hpk, hnk⟩
      cases d_decomp r s with
      | inl hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_neg_shift a k, d_pos_shift b l, neg_mul_pos_d a b]
          apply d_eq_of_cross
          have hL : k * l + (a + k) * (b + l) = a * b + ((a * l + k * b) + (k * l + k * l)) := by
            rw [Nat.add_comm (k * l) ((a + k) * (b + l))]
            rw [nat_add_mul_af a k (b + l), Nat.mul_add a b l, Nat.mul_add k b l]
            rw [Nat.add_assoc (a * b) (a * l) (k * b + k * l)]
            rw [Nat.add_assoc (a * b) (a * l + (k * b + k * l)) (k * l)]
            rw [← Nat.add_assoc (a * l) (k * b) (k * l)]
            rw [Nat.add_assoc (a * l + k * b) (k * l) (k * l)]
          have hR : k * (b + l) + (a + k) * l = (a * l + k * b) + (k * l + k * l) := by
            rw [Nat.add_comm (k * (b + l)) ((a + k) * l)]
            rw [nat_add_mul_af a k l, Nat.mul_add k b l, nat_add_four_swap (a * l) (k * l) (k * b) (k * l)]
          rw [Nat.zero_add, hL, hR, Nat.add_comm ((a * l + k * b) + (k * l + k * l)) (a * b)]
      | inr hr =>
          rcases hr with ⟨b, l, hrl, hsl⟩
          rw [hpk, hnk, hrl, hsl, d_neg_shift a k, d_neg_shift b l, neg_mul_neg_d a b]
          apply d_eq_of_cross
          have hL : k * (b + l) + (a + k) * l = (a * l + k * b) + (k * l + k * l) := by
            rw [Nat.add_comm (k * (b + l)) ((a + k) * l)]
            rw [nat_add_mul_af a k l, Nat.mul_add k b l, nat_add_four_swap (a * l) (k * l) (k * b) (k * l)]
          have hR : k * l + (a + k) * (b + l) = a * b + ((a * l + k * b) + (k * l + k * l)) := by
            rw [Nat.add_comm (k * l) ((a + k) * (b + l))]
            rw [nat_add_mul_af a k (b + l), Nat.mul_add a b l, Nat.mul_add k b l]
            rw [Nat.add_assoc (a * b) (a * l) (k * b + k * l)]
            rw [Nat.add_assoc (a * b) (a * l + (k * b + k * l)) (k * l)]
            rw [← Nat.add_assoc (a * l) (k * b) (k * l)]
            rw [Nat.add_assoc (a * l + k * b) (k * l) (k * l)]
          rw [hL, hR, Nat.add_zero]

theorem int_eq_D (x : Int) : ∃ p n : Nat, x = D p n := by
  cases x with
  | ofNat a => exact ⟨a, 0, (d_pos a).symm⟩
  | negSucc a => exact ⟨0, a + 1, rfl⟩

theorem zadd_comm (x y : Int) : x + y = y + x := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  rcases int_eq_D y with ⟨r, s, hy⟩
  rw [hx, hy, d_add, d_add, Nat.add_comm p r, Nat.add_comm n s]

theorem zadd_assoc (x y z : Int) : x + y + z = x + (y + z) := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  rcases int_eq_D y with ⟨r, s, hy⟩
  rcases int_eq_D z with ⟨u, v, hz⟩
  rw [hx, hy, hz, d_add, d_add, d_add, d_add, Nat.add_assoc p r u, Nat.add_assoc n s v]

theorem zzero_add (x : Int) : 0 + x = x := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  have hz : (0 : Int) = D 0 0 := rfl
  rw [hx, hz, d_add, Nat.zero_add p, Nat.zero_add n]

theorem zadd_zero (x : Int) : x + 0 = x := by
  rw [zadd_comm x 0]
  exact zzero_add x

theorem zadd_neg_self (x : Int) : x + (-x) = 0 := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  rw [hx, d_neg, d_add, Nat.add_comm n p, d_self_zero]

theorem zsub_eq_add_neg (x y : Int) : x - y = x + (-y) := rfl

theorem zadd_sub_cancel (x y : Int) : (x + y) - y = x := by
  rw [zsub_eq_add_neg, zadd_assoc, zadd_neg_self, zadd_zero]

theorem zmul_comm (x y : Int) : x * y = y * x := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  rcases int_eq_D y with ⟨r, s, hy⟩
  rw [hx, hy, d_mul, d_mul, Nat.mul_comm p r, Nat.mul_comm n s,
      Nat.mul_comm p s, Nat.mul_comm n r, Nat.add_comm (s * p) (r * n)]

theorem zmul_zero (x : Int) : x * 0 = 0 := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  have hz : (0 : Int) = D 0 0 := rfl
  rw [hx, hz, d_mul, Nat.mul_zero, Nat.mul_zero, Nat.add_zero]

theorem zmul_neg (x y : Int) : x * (-y) = -(x * y) := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  rcases int_eq_D y with ⟨r, s, hy⟩
  rw [hx, hy, d_neg, d_mul, d_mul, d_neg]

theorem zneg_mul (x y : Int) : (-x) * y = -(x * y) := by
  rw [zmul_comm (-x) y, zmul_neg y x, zmul_comm y x]

theorem zmul_add (x y z : Int) : x * (y + z) = x * y + x * z := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  rcases int_eq_D y with ⟨r, s, hy⟩
  rcases int_eq_D z with ⟨u, v, hz⟩
  rw [hx, hy, hz, d_add, d_mul, d_mul, d_mul, d_add]
  rw [Nat.mul_add p r u, Nat.mul_add n s v, Nat.mul_add p s v, Nat.mul_add n r u]
  rw [nat_add_four_swap (p * r) (p * u) (n * s) (n * v)]
  rw [nat_add_four_swap (p * s) (p * v) (n * r) (n * u)]

theorem zadd_mul (x y z : Int) : (x + y) * z = x * z + y * z := by
  rw [zmul_comm (x + y) z, zmul_add z x y, zmul_comm z x, zmul_comm z y]

theorem zsub_mul (x y z : Int) : (x - y) * z = x * z - y * z := by
  rw [zsub_eq_add_neg, zadd_mul, zneg_mul]
  rfl

theorem zmul_assoc (x y z : Int) : (x * y) * z = x * (y * z) := by
  rcases int_eq_D x with ⟨p, n, hx⟩
  rcases int_eq_D y with ⟨r, s, hy⟩
  rcases int_eq_D z with ⟨u, v, hz⟩
  rw [hx, hy, hz, d_mul, d_mul, d_mul, d_mul]
  rw [nat_add_mul_af (p * r) (n * s) u, nat_add_mul_af (p * s) (n * r) v]
  rw [nat_add_mul_af (p * r) (n * s) v, nat_add_mul_af (p * s) (n * r) u]
  rw [Nat.mul_add p (r * u) (s * v), Nat.mul_add n (r * v) (s * u)]
  rw [Nat.mul_add p (r * v) (s * u), Nat.mul_add n (r * u) (s * v)]
  rw [nat_mul_assoc_af p r u, nat_mul_assoc_af n s u, nat_mul_assoc_af p s v, nat_mul_assoc_af n r v]
  rw [nat_mul_assoc_af p r v, nat_mul_assoc_af n s v, nat_mul_assoc_af p s u, nat_mul_assoc_af n r u]
  rw [nat_add_four_swap (p * (r * u)) (n * (s * u)) (p * (s * v)) (n * (r * v))]
  rw [Nat.add_comm (n * (s * u)) (n * (r * v))]
  rw [nat_add_four_swap (p * (r * v)) (n * (s * v)) (p * (s * u)) (n * (r * u))]
  rw [Nat.add_comm (n * (s * v)) (n * (r * u))]

theorem zadd_four_swap (a b c d : Int) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [zadd_assoc a b (c + d), ← zadd_assoc b c d, zadd_comm b c, zadd_assoc c b d, ← zadd_assoc a c (b + d)]

end E8Gemv
