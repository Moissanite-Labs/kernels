import Init

/-!
A packed word of width w is Fin (2^w). Digits appear least significant first.
The proofs stay constructive, including the inverse modulo an arbitrary M.
Several arithmetic facts are reproved directly to keep every theorem free of
dependencies on propositional extensionality, quotient soundness and choice.
-/
namespace Certified

/-! ### Quotient and remainder -/

theorem restore {x y : Nat} (h : y ≤ x) : x - y + y = x := by
  induction y generalizing x with
  | zero => rfl
  | succ y ih =>
    cases x with
    | zero => exact False.elim (Nat.not_lt_zero y h)
    | succ x =>
      rw [Nat.succ_sub_succ_eq_sub, Nat.add_succ, ih (Nat.le_of_succ_le_succ h)]

theorem splitLoop (b : Nat) (hb : 0 < b) (fuel x : Nat) (hx : x < fuel) :
    b * Nat.div.go b hb fuel x hx + Nat.modCore.go b hb fuel x hx = x := by
  induction fuel generalizing x with
  | zero => exact False.elim (Nat.not_lt_zero x hx)
  | succ fuel ih =>
    rw [Nat.div.go.eq_1, Nat.modCore.go.eq_1]
    by_cases h : b ≤ x
    · have hs := Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.lt_of_lt_of_le hb h) hb)
        (Nat.le_of_lt_succ hx)
      rw [dite_eq_left h, dite_eq_left h, Nat.mul_succ, Nat.add_right_comm, ih _ hs, restore h]
    · rw [dite_eq_right h, dite_eq_right h, Nat.mul_zero, Nat.zero_add]

theorem split (x : Nat) {b : Nat} (hb : 0 < b) : b * (x / b) + x % b = x := by
  change b * Nat.div x b + Nat.mod x b = x
  rw [Nat.div.eq_def, dite_eq_left hb]
  cases x with
  | zero =>
    have hn : ¬ b ≤ 0 := fun h => Nat.lt_irrefl 0 (Nat.lt_of_lt_of_le hb h)
    rw [Nat.div.go.eq_1, dite_eq_right hn, Nat.mul_zero, Nat.mod.eq_1]
  | succ x =>
    rw [Nat.mod.eq_2]
    by_cases h : b ≤ x.succ
    · rw [ite_eq_left h, Nat.modCore.eq_def, dite_eq_left hb]
      exact splitLoop b hb _ _ _
    · rw [ite_eq_right h, Nat.div.go.eq_1, dite_eq_right h, Nat.mul_zero, Nat.zero_add]

theorem blockLess {b i j r : Nat} (hr : r < b) (h : i < j) :
    b * i + r < b * j := by
  have h' := Nat.mul_le_mul_left b h
  rw [Nat.mul_succ] at h'
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hr _) h'

theorem cancelLeft {x y : Nat} (n : Nat) (h : n + x = n + y) : x = y := by
  induction n with
  | zero =>
    rw [Nat.zero_add, Nat.zero_add] at h
    exact h
  | succ n ih =>
    rw [Nat.succ_add, Nat.succ_add] at h
    exact ih (Nat.succ.inj h)

theorem splitUnique {q r b : Nat} (hr : r < b) :
    (b * q + r) / b = q ∧ (b * q + r) % b = r := by
  have hb := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have hs := split (b * q + r) hb
  have hq : (b * q + r) / b = q := by
    rcases Nat.lt_trichotomy ((b * q + r) / b) q with h|h|h
    · have ht := blockLess (Nat.mod_lt (b * q + r) hb) h
      rw [hs] at ht
      exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) ht))
    · exact h
    · have ht := Nat.lt_of_lt_of_le (blockLess hr h)
        (Nat.le_add_right _ ((b * q + r) % b))
      rw [hs] at ht
      exact False.elim (Nat.lt_irrefl _ ht)
  rw [hq] at hs
  exact ⟨hq, cancelLeft _ hs⟩

/-! ### Little-endian bit packing -/

def Fields (b n : Nat) : Type := Nat.rec Unit (fun _ ts => Fin b × ts) n

def push {b n : Nat} (r : Fin b) (q : Fin (b ^ n)) : Fin (b ^ (n + 1)) :=
  ⟨b * q.val + r.val, by
    rw [Nat.pow_succ, Nat.mul_comm (b ^ n)]
    exact blockLess r.isLt q.isLt⟩

def drop {b n : Nat} (hb : 0 < b) (w : Fin (b ^ (n + 1))) : Fin (b ^ n) :=
  ⟨w.val / b, by
    have hw : w.val < b * b ^ n := Nat.lt_of_lt_of_eq w.isLt
      ((Nat.pow_succ b n).trans (Nat.mul_comm _ _))
    have hs := split w.val hb
    apply Nat.lt_of_not_le
    intro h
    have ht := Nat.le_trans (Nat.mul_le_mul_left b h) (Nat.le_add_right _ (w.val % b))
    rw [hs] at ht
    exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le hw ht)⟩

def pack (b n : Nat) : Fields b n → Fin (b ^ n) :=
  Nat.rec (motive := fun i => Fields b i → Fin (b ^ i))
    (fun _ => ⟨0, Nat.lt_succ_self 0⟩) (fun _ recFn xs => push xs.1 (recFn xs.2)) n

def unpack {b : Nat} (hb : 0 < b) (n : Nat) : Fin (b ^ n) → Fields b n :=
  Nat.rec (motive := fun i => Fin (b ^ i) → Fields b i)
    (fun _ => ()) (fun _ recFn w =>
      (⟨w.val % b, Nat.mod_lt _ hb⟩, recFn (drop hb w))) n

theorem fieldsRoundTrip {b : Nat} (hb : 0 < b) (n : Nat) (xs : Fields b n) :
    unpack hb n (pack b n xs) = xs := by
  induction n with
  | zero => rfl
  | succ n ih =>
    let q := pack b n xs.2
    have hd : drop hb (push xs.1 q) = q := Fin.ext (splitUnique xs.1.isLt).1
    change (⟨(push xs.1 q).val % b, _⟩, unpack hb n (drop hb (push xs.1 q))) =
      (xs.1, xs.2)
    rw [hd, show unpack hb n q = xs.2 from ih xs.2]
    exact congrArg (fun t : Fin b => (t, xs.2)) (Fin.ext (splitUnique xs.1.isLt).2)

theorem wordRoundTrip {b : Nat} (hb : 0 < b) (n : Nat) (w : Fin (b ^ n)) :
    pack b n (unpack hb n w) = w := by
  induction n with
  | zero => exact Fin.ext (Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ w.isLt)).symm
  | succ n ih =>
    change push ⟨w.val % b, Nat.mod_lt _ hb⟩ (pack b n (unpack hb n (drop hb w))) = w
    rw [ih]
    exact Fin.ext (split w.val hb)

def Inverses {X Y : Type} (f : X → Y) (g : Y → X) : Prop :=
  (∀ x, g (f x) = x) ∧ (∀ y, f (g y) = y)

abbrev Word (w : Nat) := Fin (2 ^ w)

theorem lut4 : Inverses (pack 16 8 : Fields 16 8 → Word 32) (unpack (by decide) 8) :=
  ⟨fieldsRoundTrip _ 8, wordRoundTrip _ 8⟩

theorem lut3 : Inverses (pack 8 8 : Fields 8 8 → Word 24) (unpack (by decide) 8) :=
  ⟨fieldsRoundTrip _ 8, wordRoundTrip _ 8⟩

abbrev ThreeWords := Fields (2 ^ 32) 3

def pack96 (xs : Fields 8 32) : ThreeWords :=
  unpack (b := 2 ^ 32) (by decide) 3 (pack 8 32 xs)

def unpack96 (w : ThreeWords) : Fields 8 32 :=
  unpack (b := 8) (by decide) 32 (pack (2 ^ 32) 3 w)

theorem recode {X Y Z : Type} {f : X → Z} {g : Z → X} {p : Y → Z} {q : Z → Y}
    (hf : Inverses f g) (hp : Inverses p q) :
    Inverses (fun x => q (f x)) (fun y => g (p y)) :=
  ⟨fun x => (congrArg g (hp.2 _)).trans (hf.1 x),
   fun y => (congrArg q (hf.2 _)).trans (hp.1 y)⟩

theorem radix {b : Nat} (hb : 0 < b) (n : Nat) :
    Inverses (pack b n) (unpack hb n) :=
  ⟨fieldsRoundTrip hb n, wordRoundTrip hb n⟩

/-- The 96-bit integer in the middle is shared, so this includes fields
    that cross either of the two internal 32-bit word boundaries. -/
theorem lut3x32 : Inverses pack96 unpack96 :=
  recode (Z := Word 96) (radix (b := 8) (by decide) 32)
    (radix (b := 2 ^ 32) (by decide) 3)

/-! ### XOR on the low five bits of a word address -/

def xor1 (x y : Fin 2) : Fin 2 :=
  if x = y then ⟨0, by decide⟩ else ⟨1, by decide⟩

theorem xor1Twice : ∀ (a b : Fin 2), xor1 a (xor1 a b) = b := by decide

def xorBits (n : Nat) : Fields 2 n → Fields 2 n → Fields 2 n :=
  Nat.rec (motive := fun i => Fields 2 i → Fields 2 i → Fields 2 i)
    (fun _ _ => ()) (fun _ recFn a b => (xor1 a.1 b.1, recFn a.2 b.2)) n

theorem xorTwice (n : Nat) (a b : Fields 2 n) : xorBits n a (xorBits n a b) = b := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change (xor1 a.1 (xor1 a.1 b.1), xorBits n a.2 (xorBits n a.2 b.2)) = (b.1, b.2)
    rw [xor1Twice]
    exact congrArg (fun t : Fields 2 n => (b.1, t)) (ih a.2 b.2)

def xorWord (n : Nat) (mask x : Word n) : Word n :=
  pack 2 n (xorBits n (unpack (by decide) n mask) (unpack (by decide) n x))

theorem xorInvolution (n : Nat) (mask x : Word n) : xorWord n mask (xorWord n mask x) = x := by
  unfold xorWord
  rw [fieldsRoundTrip, xorTwice, wordRoundTrip]

theorem xorBanks (mask : Fin 32) : Inverses (xorWord 5 mask) (xorWord 5 mask) :=
  ⟨xorInvolution _ _, xorInvolution _ _⟩

theorem noConflict {X Y : Type} {f : X → Y} {g : Y → X} (h : Inverses f g)
    {x y : X} (hne : x ≠ y) : f x ≠ f y :=
  fun he => hne ((h.1 x).symm.trans ((congrArg g he).trans (h.1 y)))

theorem xorNoConflict (mask : Fin 32) {x y : Fin 32} (hne : x ≠ y) :
    xorWord 5 mask x ≠ xorWord 5 mask y :=
  noConflict (xorBanks mask) hne

/-! ### Double buffering -/

theorem smallRem {x b : Nat} (h : x < b) : x % b = x := by
  have hs := (splitUnique (q := 0) h).2
  rw [Nat.mul_zero, Nat.zero_add] at hs
  exact hs

theorem skipBlock (x q : Nat) {b : Nat} (hb : 0 < b) :
    (b * q + x) % b = x % b := by
  have hs := (splitUnique (q := q + x / b) (Nat.mod_lt x hb)).2
  rw [Nat.mul_add, Nat.add_assoc, split x hb] at hs
  exact hs

/-- A producer writing the next tile cannot address the current read slot.
    Completion of writes and reads still requires the kernel's barriers. -/
theorem fetchWrite (t : Nat) : (t + 1) % 2 ≠ t % 2 := by
  have hs : (t + 1) % 2 = (t % 2 + 1) % 2 := by
    have h := skipBlock (t % 2 + 1) (t / 2) (b := 2) (by decide)
    rw [← Nat.add_assoc, split t (by decide)] at h
    exact h
  rw [hs]
  have oneOrZero : ∀ x : Fin 2, (x.val + 1) % 2 ≠ x.val := by decide
  exact oneOrZero ⟨t % 2, Nat.mod_lt _ (by decide)⟩

/-! ### Congruences and a constructive inverse for coprime strides -/

theorem distribute (x y z : Nat) : (x + y) * z = x * z + y * z := by
  rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm z x, Nat.mul_comm z y]

theorem assoc (x y z : Nat) : x * y * z = x * (y * z) := by
  induction z with
  | zero => rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero]
  | succ z ih => rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_add, ih]

theorem addRem {m : Nat} (hm : 0 < m) (x y : Nat) :
    (x % m + y) % m = (x + y) % m := by
  have h := skipBlock (x % m + y) (x / m) hm
  rw [← Nat.add_assoc, split x hm] at h
  exact h.symm

theorem mulRem {m : Nat} (hm : 0 < m) (x y : Nat) :
    (x % m * y) % m = (x * y) % m := by
  have h := skipBlock (x % m * y) (x / m * y) hm
  rw [← assoc, ← distribute, split x hm] at h
  exact h.symm

theorem addCong {m x y x' y' : Nat} (hm : 0 < m) (hx : x % m = x' % m)
    (hy : y % m = y' % m) : (x + y) % m = (x' + y') % m := by
  rw [← addRem hm x, hx, addRem hm, Nat.add_comm x', ← addRem hm y,
    hy, addRem hm, Nat.add_comm y']

theorem mulCong {m x y x' y' : Nat} (hm : 0 < m) (hx : x % m = x' % m)
    (hy : y % m = y' % m) : (x * y) % m = (x' * y') % m := by
  rw [← mulRem hm x, hx, mulRem hm, Nat.mul_comm x', ← mulRem hm y,
    hy, mulRem hm, Nat.mul_comm y']

/-- The natural number (m - 1) * y acts as -y modulo m. -/
theorem subtractRem {m : Nat} (hm : 0 < m) (x y : Nat) :
    (x + y + (m - 1) * y) % m = x % m := by
  have hs : y + (m - 1) * y = m * y := by
    rw [Nat.add_comm, ← Nat.succ_mul, Nat.succ_eq_add_one, restore (y := 1) hm]
  rw [Nat.add_assoc, hs, Nat.add_comm, skipBlock _ _ hm]

def Reach (a m x : Nat) : Prop := ∃ t, (a * t) % m = x % m

theorem reachRem {a m x y : Nat} (hm : 0 < m) (hx : Reach a m x) (hy : Reach a m y)
    (h : 0 < x) : Reach a m (y % x) := by
  obtain ⟨s, hs⟩ := hx
  obtain ⟨t, ht⟩ := hy
  let c := (y / x) * (m - 1)
  refine ⟨t + s * c, ?_⟩
  rw [Nat.mul_add, ← assoc]
  apply Eq.trans (addCong hm ht (mulCong hm hs (Eq.refl (c % m))))
  have he : y % x + x * (y / x) = y := by rw [Nat.add_comm, split y h]
  have hr := subtractRem hm (y % x) (x * (y / x))
  rw [he, Nat.mul_comm (m - 1), assoc] at hr
  exact hr

/- We expose only the decreasing argument of Init's Euclidean recursion.
   This gives induction on the available fuel without function extensionality. -/
abbrev Input := (_ : Nat) ×' Nat

def measure₁ (p : Input) : Nat := PSigma.casesOn p fun m _ => m

abbrev Smaller := InvImage (fun x y => x < y) measure₁

def euclidStep (p : Input) (recFn : (q : Input) → Smaller q p → Nat) : Nat :=
  PSigma.casesOn (motive := fun x => ((q : Input) → Smaller q x → Nat) → Nat)
    p (fun m n r => if h : m = 0 then n else
      r ⟨n % m, m⟩ (Nat.mod_lt _ (Nat.pos_of_ne_zero h))) recFn

def euclid (fuel m n : Nat) (h : m < fuel) : Nat :=
  WellFounded.Nat.fix.go (motive := fun _ => Nat) measure₁ euclidStep fuel ⟨m,n⟩ h

attribute [local semireducible] Nat.gcd

theorem gcdFuel (a b : Nat) :
    Nat.gcd a b = euclid (WellFounded.Nat.eager a.succ) a b
      ((WellFounded.Nat.eager_eq a.succ).symm ▸ Nat.lt_succ_self a) := by rfl

theorem euclidNext (f a b : Nat) (h : a < f.succ) :
    euclid f.succ a b h = if ha : a = 0 then b else
      euclid f (b % a) a (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pos_of_ne_zero ha))
         (Nat.le_of_lt_succ h)) := by rfl

theorem reachGcd {a m : Nat} (hm : 0 < m) (fuel x y : Nat) (h : x < fuel)
    (hx : Reach a m x) (hy : Reach a m y) : Reach a m (euclid fuel x y h) := by
  induction fuel generalizing x y with
  | zero => exact False.elim (Nat.not_lt_zero x h)
  | succ f ih =>
    rw [euclidNext]
    by_cases hz : x = 0
    · rw [dite_eq_left hz]
      exact hy
    · rw [dite_eq_right hz]
      exact ih _ _ _ (reachRem hm hx hy (Nat.pos_of_ne_zero hz)) hx

theorem inverseExists {a m : Nat} (hm : 0 < m) (hg : Nat.gcd a m = 1) :
    ∃ u, (a * u) % m = 1 % m := by
  have ha : Reach a m a := ⟨1, by rw [Nat.mul_one]⟩
  have h0 : Reach a m m := by
    refine ⟨0, ?_⟩
    have he := skipBlock 0 1 hm
    rw [Nat.mul_one, Nat.add_zero] at he
    rw [Nat.mul_zero, he]
  change Reach a m 1
  rw [← hg, gcdFuel]
  exact reachGcd hm _ _ _ _ ha h0

def rotate {m : Nat} (hm : 0 < m) (b : Nat) (x : Fin m) : Fin m :=
  ⟨(x.val + b) % m, Nat.mod_lt _ hm⟩

def scale {m : Nat} (hm : 0 < m) (a : Nat) (x : Fin m) : Fin m :=
  ⟨(a * x.val) % m, Nat.mod_lt _ hm⟩

theorem rotationInverse {m : Nat} (hm : 0 < m) (b : Nat) :
    Inverses (rotate hm b) (rotate hm ((m - 1) * b)) := by
  constructor
  · intro x
    apply Fin.ext
    change ((x.val + b) % m + (m - 1) * b) % m = x.val
    rw [addRem hm, subtractRem hm, smallRem x.isLt]
  · intro x
    apply Fin.ext
    change ((x.val + (m - 1) * b) % m + b) % m = x.val
    rw [addRem hm, Nat.add_right_comm, subtractRem hm, smallRem x.isLt]

theorem unscale {a u m : Nat} (hm : 0 < m) (hu : (u * a) % m = 1 % m) (x : Fin m) :
    scale hm u (scale hm a x) = x := by
  apply Fin.ext
  change (u * ((a * x.val) % m)) % m = x.val
  rw [Nat.mul_comm, mulRem hm, Nat.mul_comm, ← assoc,
    mulCong hm hu (Eq.refl (x.val % m)), Nat.one_mul, smallRem x.isLt]

def stride {m : Nat} (hm : 0 < m) (a b : Nat) (x : Fin m) : Fin m :=
  ⟨(a * x.val + b) % m, Nat.mod_lt _ hm⟩

theorem decompose {m : Nat} (hm : 0 < m) (a b : Nat) (x : Fin m) :
    stride hm a b x = rotate hm b (scale hm a x) :=
  Fin.ext (addRem hm (a * x.val) b).symm

/-- Covers every coprime multiplier, including the selected Lucas number,
    and every column offset. The inverse subtracts b and multiplies by u. -/
theorem coprimeLucas {a m : Nat} (hm : 0 < m) (hg : Nat.gcd a m = 1) (b : Nat) :
    ∃ u, Inverses (stride hm a b) (fun y => scale hm u (rotate hm ((m - 1) * b) y)) := by
  obtain ⟨u, hu⟩ := inverseExists hm hg
  have hu' : (u * a) % m = 1 % m := by rw [Nat.mul_comm, hu]
  refine ⟨u, ?_, ?_⟩
  · intro x
    change scale hm u (rotate hm ((m - 1) * b) (stride hm a b x)) = x
    rw [decompose, (rotationInverse hm b).1, unscale hm hu']
  · intro y
    rw [decompose, unscale hm hu, (rotationInverse hm b).2]

theorem strideNoConflict {a m : Nat} (hm : 0 < m) (hg : Nat.gcd a m = 1) (b : Nat)
    {x y : Fin m} (hne : x ≠ y) : stride hm a b x ≠ stride hm a b y := by
  obtain ⟨_, hi⟩ := coprimeLucas hm hg b
  exact noConflict hi hne

/-- Arbitrary upper address bits, such as the row and buffer indices,
    preserve a bijection on the low five bits of the shared word address. -/
theorem physicalBanks {f g : Fin 32 → Fin 32} (hi : Inverses f g)
    (row : Fin 32 → Nat) {x y : Fin 32} (hne : x ≠ y) :
    (32 * row x + (f x).val) % 32 ≠ (32 * row y + (f y).val) % 32 := by
  rw [skipBlock _ _ (by decide), skipBlock _ _ (by decide),
    smallRem (f x).isLt, smallRem (f y).isLt]
  exact fun he => noConflict hi hne (Fin.ext he)

/-- Every word of a producer tile lies outside the consumer's entire slot. -/
theorem slotRanges (t : Nat) {words i j : Nat} (hi : i < words) (hj : j < words) :
    words * ((t + 1) % 2) + i ≠ words * (t % 2) + j := by
  intro he
  have h := congrArg (fun x => x / words) he
  exact fetchWrite t ((splitUnique (q := (t+1)%2) hi).1.symm.trans
    (h.trans (splitUnique (q := t%2) hj).1))

/-- Column load with b equal to column plus phase. -/
theorem column13 (col phase : Nat) {x y : Fin 32} (hne : x ≠ y) :
    (32 * col + (13*x.val+(col+phase))%32)%32 ≠ (32 * col + (13*y.val+(col+phase))%32)%32 := by
  obtain ⟨_, h⟩ := coprimeLucas (a := 13) (m := 32) (by decide) (by decide) (col+phase)
  exact physicalBanks h (fun _ => col) hne

/-- Row store. The high address bits can vary from lane to lane. -/
theorem panelStore (b : Nat) (panel : Fin 32 → Nat) {x y : Fin 32} (hne : x ≠ y) :
    (32 * panel x + (x.val+b)%32)%32 ≠ (32 * panel y + (y.val+b)%32)%32 :=
  physicalBanks (rotationInverse (m := 32) (by decide) b) panel hne

end Certified
