prelude
import Init.Data.Int.Basic

namespace Guard

-- Each pass owns a disjoint interval of cache addresses, one per layer.
def index (width pass layer : Nat) := pass * width + layer

theorem ordered {w i j a b : Nat} (ha : a < w) (h : i < j) :
    index w i a < index w j b := by
  have step : i * w + w ≤ j * w := by
    rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right w h
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left ha (i * w)) (Nat.le_add_right_of_le step)

theorem uniqueOffset {o a b : Nat} (e : o + a = o + b) : a = b := by
  cases Nat.lt_trichotomy a b with
  | inl h => exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_eq (Nat.add_lt_add_left h o) e.symm))
  | inr h => cases h with
    | inl eq => exact eq
    | inr h => exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_eq (Nat.add_lt_add_left h o) e))

theorem indexInjective {w i j a b : Nat} (ha : a < w) (hb : b < w)
    (e : index w i a = index w j b) : i = j ∧ a = b := by
  cases Nat.lt_trichotomy i j with
  | inl h => exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_eq (ordered ha h) e.symm))
  | inr h => cases h with
    | inl eq => cases eq; exact ⟨rfl, uniqueOffset e⟩
    | inr h => exact False.elim (Nat.lt_irrefl _ (Nat.lt_of_lt_of_eq (ordered hb h) e))

-- The outer index separates sequences, the inner one separates passes.
theorem cacheInjective {s t passes layers i j a b : Nat}
    (hi : i < passes) (hj : j < passes) (ha : a < layers) (hb : b < layers)
    (e : index (passes * layers) s (index layers i a) =
         index (passes * layers) t (index layers j b)) :
    s = t ∧ i = j ∧ a = b := by
  have outer := indexInjective (ordered (b := 0) ha hi) (ordered (b := 0) hb hj) e
  exact ⟨outer.1, indexInjective ha hb outer.2⟩

abbrev Key := Nat × Nat × Nat  -- sequence, pass, layer
def spill (k : Key) := (k.1, k.2.2)

theorem singlePass {s t i j : Nat} (h : spill (s, 0, i) = spill (t, 0, j)) :
    (s, 0, i) = (t, 0, j) := congrArg (fun x => (x.1, 0, x.2)) h

theorem secondPass :
    spill (7, 0, 2) = spill (7, 1, 2) ∧ index 4 0 2 ≠ index 4 1 2 :=
  ⟨rfl, by decide⟩

-- A resident value takes precedence over the last write to its backing word.
-- Write-back also handles an absent victim by storing the same word again.
structure Cache where
  resident : Key → Option Nat
  backing : Nat → Nat

def valid (passes layers : Nat) (k : Key) := k.2.1 < passes ∧ k.2.2 < layers
def address (passes layers : Nat) (k : Key) :=
  index (passes * layers) k.1 (index layers k.2.1 k.2.2)

def load (addr : Key → Nat) (c : Cache) (q : Key) : Nat :=
  match c.resident q with
  | .some v => v
  | .none => c.backing (addr q)

def evict (addr : Key → Nat) (c : Cache) (k : Key) : Cache where
  resident q := if q = k then none else c.resident q
  backing i := if i = addr k then load addr c k else c.backing i

theorem evictPreserves {passes layers : Nat} {q k : Key} (c : Cache)
    (hq : valid passes layers q) (hk : valid passes layers k) :
    let addr := address passes layers
    load addr (evict addr c k) q = load addr c q := by
  intro addr
  cases decEq q k with
  | isTrue eq =>
    cases eq
    dsimp only [load, evict]
    rw [ite_eq_left rfl, ite_eq_left rfl]
  | isFalse ne =>
    have apart : addr q ≠ addr k := by
      intro e
      have p := cacheInjective hq.1 hk.1 hq.2 hk.2 e
      apply ne
      change (q.1, q.2.1, q.2.2) = (k.1, k.2.1, k.2.2)
      rw [p.1, p.2.1, p.2.2]
    dsimp only [load, evict]
    rw [ite_eq_right ne, ite_eq_right apart]

-- The two dirty pass values are one and three. Evicting both in order
-- reproduces the stale reload when the pass is absent from the backing key.
def reload (addr : Key → Nat) : Nat :=
  let dirty : Cache := ⟨fun k => if k = (0, 0, 0) then some 1 else
      if k = (0, 1, 0) then some 3 else none, fun _ => 0⟩
  let first := evict addr dirty (0, 0, 0)
  load addr (evict addr first (0, 1, 0)) (0, 0, 0)

theorem staleReload :
    reload (address 2 2) = 1 ∧ reload (fun k => index 2 k.1 k.2.2) = 3 :=
  ⟨rfl, rfl⟩

-- Project the cache onto one slot. Its peers can commit to any unlocked key.
-- mem denotes the latest logical values, whether resident or written back.
abbrev Mem := Key → Nat
abbrev Entry := Key × Nat × Nat  -- owner, value read, value written
def put (mem : Mem) (k : Key) (v : Nat) : Mem := fun q => if q = k then v else mem q

structure Tag where
  key : Key
  epoch : Nat

inductive Slot where
  | idle (epoch : Nat)
  | pending (tag : Tag) (value : Nat)
  | ready (tag : Tag) (value : Nat)

def epoch : Slot → Nat
  | .idle e => e
  | .pending t _ | .ready t _ => t.epoch

def unlocked (k : Key) : Slot → Prop
  | .idle _ => True
  | .pending t _ | .ready t _ => t.key ≠ k

def stable (m : Mem) : Slot → Prop
  | .idle _ => True
  | .pending t v | .ready t v => m t.key = v

-- Record commits newest first. Only a matching ready ticket can drain.
inductive Run (start : Slot) (initial : Mem) : Slot → Mem → List Entry → Prop where
  | nil : Run start initial start initial .nil
  | issue {e m es} (t : Tag) : Run start initial (.idle e) m es → e < t.epoch →
      Run start initial (.pending t (m t.key)) m es
  | publish {t v m es} : Run start initial (.pending t v) m es →
      Run start initial (.ready t v) m es
  | drain {t v m es} (w : Nat) : Run start initial (.ready t v) m es →
      Run start initial (.idle t.epoch) (put m t.key w) ((t.key, v, w) :: es)
  | peer {s m es} (k : Key) (w : Nat) : Run start initial s m es → unlocked k s →
      Run start initial s (put m k w) ((k, m k, w) :: es)

inductive Serial (initial : Mem) : Mem → List Entry → Prop where
  | nil : Serial initial initial .nil
  | commit {m es} (k : Key) (w : Nat) : Serial initial m es →
      Serial initial (put m k w) ((k, m k, w) :: es)

theorem stablePeer {s : Slot} {m : Mem} {k : Key} {w : Nat}
    (h : stable m s) (free : unlocked k s) : stable (put m k w) s := by
  cases s with
  | idle => exact True.intro
  | pending t v | ready t v =>
    change (if t.key = k then w else m t.key) = v
    rw [ite_eq_right free]
    exact h

-- The pending value supplied by a prefetch after write-back agrees with
-- the serial issue rule for the logical store just before eviction.
theorem issueAfterEviction {passes layers : Nat} {k : Key} {e : Nat} (c : Cache) (t : Tag)
    (fresh : e < t.epoch) (hq : valid passes layers t.key) (hk : valid passes layers k) :
    let addr := address passes layers
    Run (.idle e) (load addr c) (.pending t (load addr (evict addr c k) t.key)) (load addr c) .nil := by
  intro addr
  rw [evictPreserves c hq hk]
  exact .issue t .nil fresh

theorem linearises {s s' : Slot} {m m' : Mem} {es : List Entry}
    (r : Run s m s' m' es) (h : stable m s) :
    stable m' s' ∧ Serial m m' es ∧ epoch s ≤ epoch s' := by
  induction r with
  | nil => exact ⟨h, .nil, Nat.le_refl _⟩
  | issue t _ newer ih => exact ⟨rfl, ih.2.1, Nat.le_trans ih.2.2 (Nat.le_of_lt newer)⟩
  | publish _ ih => exact ih
  | @drain t v mem es w _ ih =>
    have read : mem t.key = v := ih.1
    exact ⟨True.intro, read ▸ Serial.commit t.key w ih.2.1, ih.2.2⟩
  | peer k w _ free ih => exact ⟨stablePeer ih.1 free, .commit k w ih.2.1, ih.2.2⟩

theorem noReplay {old fresh : Tag} {v : Nat} {s : Slot} {m m' : Mem} {es : List Entry}
    (newer : old.epoch < fresh.epoch) (loaded : m fresh.key = v)
    (r : Run (.pending fresh v) m s m' es) : old.epoch ≠ epoch s :=
  fun eq => Nat.lt_irrefl _ (Nat.lt_of_lt_of_eq
    (Nat.lt_of_lt_of_le newer (linearises r loaded).2.2) eq.symm)

-- Pass one can commit while pass zero is still loading the same layer.
theorem successfulDrain :
    Run (.idle 0) (fun _ => 0) (.idle 1)
      (put (put (fun _ => 0) (7, 1, 2) 2) (7, 0, 2) 1)
      (((7, 0, 2), 0, 1) :: ((7, 1, 2), 0, 2) :: .nil) :=
  .drain 1 (.publish (.peer (7, 1, 2) 2 (.issue ⟨(7, 0, 2), 1⟩ .nil (Nat.lt_succ_self 0))
    (by change (7, 0, 2) ≠ (7, 1, 2); decide)))

-- Represent the low five bits structurally so XOR reduces in the kernel.
inductive Bits : Nat → Type where
  | nil : Bits 0
  | cons {n : Nat} (hi : Bool) (tail : Bits n) : Bits (n + 1)

def width : Nat → Nat
  | 0 => 1
  | n + 1 => 2 * width n

def bit (b : Bool) : Nat := if b then 1 else 0

def number : {n : Nat} → Bits n → Nat
  | 0, .nil => 0
  | n+1, .cons b xs => index (width n) (bit b) (number xs)

def xor : {n : Nat} → Bits n → Bits n → Bits n
  | 0, .nil, .nil => .nil
  | _+1, .cons b xs, .cons c ys => .cons (if c then !b else b) (xor xs ys)

theorem numberBound {n : Nat} (x : Bits n) : number x < width n := by
  induction x with
  | nil => exact Nat.lt_succ_self 0
  | @cons n b xs ih =>
    have bitBound : bit b < 2 := by cases b <;> decide
    exact ordered (b := 0) ih bitBound

theorem numberInjective {n : Nat} {x y : Bits n} (e : number x = number y) : x = y := by
  induction x with
  | nil => cases y; rfl
  | @cons n b xs ih =>
    cases y with
    | cons c ys =>
      have pair := indexInjective (i := bit b) (j := bit c) (numberBound xs) (numberBound ys) e
      have same : bit b = bit c → b = c := by cases b <;> cases c <;> decide
      rw [same pair.1, ih pair.2]

theorem xorTwice {n : Nat} (x m : Bits n) : xor (xor x m) m = x := by
  induction x with
  | nil => cases m; rfl
  | cons b xs ih =>
    cases m with
    | cons c ys =>
      have cancel : (if c then !(if c then !b else b) else (if c then !b else b)) = b := by
        cases c <;> cases b <;> rfl
      exact (congrArg (fun z => Bits.cons z (xor (xor xs ys) ys)) cancel).trans
        (congrArg (Bits.cons b) (ih ys))

theorem splitOffset {a b : Nat} (h : a ≤ b) : Exists fun k => b = a + k := by
  induction h with
  | refl => exact ⟨0, rfl⟩
  | step _ ih =>
    cases ih with
    | intro k e => exact ⟨k+1, congrArg Nat.succ e⟩

theorem offsetBound {a b c : Nat} (h : a + b < a + c) : b < c := by
  cases Nat.lt_or_ge b c with
  | inl p => exact p
  | inr p => exact False.elim (Nat.not_lt_of_ge (Nat.add_le_add_left p a) h)

theorem numberCovers (n : Nat) {b : Nat} (h : b < width n) : Exists fun x : Bits n => number x = b := by
  induction n generalizing b with
  | zero => exact ⟨.nil, Nat.le_antisymm (Nat.zero_le _) (Nat.le_of_lt_add_one h)⟩
  | succ n ih =>
    cases Nat.lt_or_ge b (width n) with
    | inl small =>
      cases ih small with
      | intro x hx =>
        refine ⟨.cons false x, ?_⟩
        change 0 * width n + number x = b
        rw [Nat.zero_mul, Nat.zero_add, hx]
    | inr large =>
      cases splitOffset large with
      | intro k e =>
        change b < 2 * width n at h
        rw [e, Nat.succ_mul, Nat.one_mul] at h
        cases ih (offsetBound h) with
        | intro x hx =>
          refine ⟨.cons true x, ?_⟩
          change 1 * width n + number x = b
          rw [Nat.one_mul, hx, e]

theorem bankBijection (m : Bits 5) :
    (∀ x, number (xor x m) < 32) ∧
    (∀ x y, number (xor x m) = number (xor y m) → x = y) ∧
    (∀ b : Nat, b < 32 → Exists fun x => number (xor x m) = b) := by
  refine ⟨fun x => numberBound (xor x m), ?_, ?_⟩
  case refine_1 =>
    intro x y h
    have same := congrArg (fun z => xor z m) (numberInjective h)
    exact (xorTwice x m).symm.trans (same.trans (xorTwice y m))
  case refine_2 =>
    intro b hb
    cases numberCovers 5 hb with
    | intro x hx => exact ⟨xor x m, (congrArg number (xorTwice x m)).trans hx⟩

-- Quotient and remainder characterise modulo dispatch without a machine divide.
theorem splitIndex {w : Nat} (hw : 0 < w) (v : Nat) :
    Exists fun g => Exists fun q => q < w ∧ v = index w g q := by
  induction v with
  | zero =>
    refine ⟨0, 0, hw, ?_⟩
    unfold index
    rw [Nat.zero_mul]
  | succ v ih =>
    cases ih with
    | intro g rem => cases rem with
      | intro q p =>
        cases Nat.lt_or_ge (q + 1) w with
        | inl next => exact ⟨g, q+1, next, congrArg Nat.succ p.2⟩
        | inr wrap =>
          have endRow : q + 1 = w := Nat.le_antisymm p.1 wrap
          refine ⟨g+1, 0, hw, ?_⟩
          rw [p.2]
          change g * w + (q + 1) = (g + 1) * w
          rw [endRow, Nat.succ_mul]

-- Every query head receives exactly one value head per group.
theorem dispatch {hk groups : Nat} (positive : 0 < hk) :
    (∀ g q, g < groups → q < hk → index hk g q < groups * hk) ∧
    (∀ v, v < groups * hk → Exists fun g => Exists fun q =>
      g < groups ∧ q < hk ∧ v = index hk g q ∧
      ∀ i j, j < hk → v = index hk i j → g = i ∧ q = j) := by
  refine ⟨fun g q hg hq => ordered (b := 0) hq hg, ?_⟩
  intro v hv
  cases splitIndex positive v with
  | intro g rem => cases rem with
    | intro q p =>
      have hg : g < groups := by
        cases Nat.lt_or_ge g groups with
        | inl small => exact small
        | inr large =>
          rw [p.2] at hv
          exact False.elim (Nat.not_lt_of_ge
            (Nat.le_add_right_of_le (Nat.mul_le_mul_right hk large)) hv)
      exact ⟨g, q, hg, p.1, p.2, fun _ _ hj e => indexInjective p.1 hj (p.2.symm.trans e)⟩

-- Given a bucket beginning at 32*q + phase, rotating to the requested bank
-- either stays in the current 32-word block or carries into the next one.
def inBank (addr bank : Nat) := bank < 32 ∧ Exists fun q => addr = index 32 q bank

theorem rotate {phase bank : Nat} (q : Nat) (hp : phase < 32) (hb : bank < 32) :
    Exists fun d => d < 32 ∧ inBank (index 32 q phase + d) bank := by
  cases Nat.lt_or_ge bank phase with
  | inl carry =>
    cases splitOffset (Nat.le_add_right_of_le (Nat.le_of_lt hp) (k := bank)) with
    | intro d e =>
      have small : phase + d < phase + 32 := by
        rw [← e, Nat.add_comm phase 32]
        exact Nat.add_lt_add_left carry 32
      refine ⟨d, offsetBound small, hb, q+1, ?_⟩
      unfold index
      rw [Nat.add_assoc, ← e, Nat.succ_mul, Nat.add_assoc]
  | inr same =>
    cases splitOffset same with
    | intro d e =>
      have small : phase + d < 32 := e ▸ hb
      refine ⟨d, Nat.lt_of_add_left_lt small, hb, q, ?_⟩
      unfold index
      rw [Nat.add_assoc, ← e]

theorem swizzledWord (origin : Nat) (lane mask : Bits 5) :
    Exists fun d => d < 32 ∧ inBank (origin + d) (number (xor lane mask)) := by
  cases splitIndex (w := 32) (by decide) origin with
  | intro q rem => cases rem with
    | intro phase hp =>
      rw [hp.2]
      exact rotate q hp.1 ((bankBijection mask).1 lane)

theorem tileBound {row rows stride col d : Nat} (hr : row < rows)
    (hc : col + 32 ≤ stride) (hd : d < 32) :
    index stride row (col + d) < rows * stride :=
  ordered (b := 0) (Nat.lt_of_lt_of_le (Nat.add_lt_add_left hd col) hc) hr

theorem planeSeparation {span a b : Nat} (ha : a < span) (hb : b < span) :
    index span 0 a < index span 1 b ∧ index span 1 b < 2 * span :=
  ⟨ordered ha (by decide), ordered (b := 0) hb (by decide)⟩

theorem naiveFaults :
    inBank (8 * 36) 0 ∧ inBank (4 * 40) 0 ∧
    index (32 * 36) 0 (32 * 36) = index (32 * 36) 1 0 :=
  ⟨⟨by decide, 9, rfl⟩, ⟨by decide, 5, rfl⟩, rfl⟩

-- Clear a common positive denominator for the input values. For a gate
-- alpha = useBank/(keep+useBank), the bank's own denominator is its mass.
-- Signed inputs can also be coordinate differences of two value streams.
theorem absSub (a b : Nat) : (Int.subNatNat a b).natAbs ≤ a + b := by
  unfold Int.subNatNat
  cases h : b - a with
  | zero => exact Nat.le_add_right_of_le (Nat.sub_le a b)
  | succ k =>
    have le : k + 1 ≤ b := h ▸ Nat.sub_le b a
    exact Nat.le_add_left_of_le le

theorem triangle (x y : Int) : (x + y).natAbs ≤ x.natAbs + y.natAbs := by
  cases x with
  | ofNat a =>
    cases y with
    | ofNat b => exact Nat.le_refl _
    | negSucc b => exact absSub a (b+1)
  | negSucc a =>
    cases y with
    | ofNat b =>
      rw [Nat.add_comm]
      exact absSub b (a+1)
    | negSucc b =>
      change a + b + 1 + 1 ≤ Nat.succ a + Nat.succ b
      rw [Nat.succ_add a (Nat.succ b)]
      exact Nat.le_refl _

theorem absScale (w : Nat) (x : Int) :
    (Int.ofNat w * x).natAbs = w * x.natAbs := by
  cases x with
  | ofNat => rfl
  | negSucc n =>
    change (Int.negOfNat (w * Nat.succ n)).natAbs = w * Nat.succ n
    cases w * Nat.succ n <;> rfl

theorem scaleSum (a b c : Nat) : a * c + b * c = (a + b) * c := by
  rw [Nat.mul_comm a, Nat.mul_comm b, ← Nat.mul_add, Nat.mul_comm]

theorem scaleTwice (a b c : Nat) : a * (b * c) = (a * b) * c := by
  induction c with
  | zero => rfl
  | succ n ih => rw [Nat.mul_succ, Nat.mul_add, ih, Nat.mul_succ]

variable {ι : Type}
abbrev Bank (ι : Type) := List (Nat × (ι → Int))

def mass : Bank ι → Nat
  | .nil => 0
  | (w, _) :: xs => w + mass xs

def dot (i : ι) : Bank ι → Int
  | .nil => 0
  | (w, x) :: xs => Int.ofNat w * x i + dot i xs

def bounded (b : Nat) : Bank ι → Prop
  | .nil => True
  | (_, x) :: xs => (∀ i, (x i).natAbs ≤ b) ∧ bounded b xs

theorem dotBound (xs : Bank ι) {b : Nat} (h : bounded b xs) (i : ι) :
    (dot i xs).natAbs ≤ mass xs * b := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons p xs ih =>
    cases p with
    | mk w x =>
      have left : (Int.ofNat w * x i).natAbs ≤ w * b := by
        rw [absScale]
        exact Nat.mul_le_mul_left _ (h.1 i)
      exact Nat.le_trans (triangle _ _) (Nat.le_trans (Nat.add_le_add left (ih h.2))
        (Nat.le_of_eq (scaleSum w (mass xs) b)))

def mix (keep useBank : Nat) (current : ι → Int) (xs : Bank ι) (i : ι) :=
  Int.ofNat (keep * mass xs) * current i + Int.ofNat useBank * dot i xs

theorem nonExpansive {keep useBank b : Nat} {current : ι → Int} {xs : Bank ι}
    (gate : 0 < keep + useBank) (weights : 0 < mass xs)
    (now : ∀ i, (current i).natAbs ≤ b) (prior : bounded b xs) :
    0 < (keep + useBank) * mass xs ∧
    ∀ i, (mix keep useBank current xs i).natAbs ≤ ((keep + useBank) * mass xs) * b := by
  refine ⟨Nat.mul_pos gate weights, ?_⟩
  intro i
  unfold mix
  refine Nat.le_trans (triangle _ _) ?_
  rw [absScale, absScale, ← scaleTwice, ← scaleTwice, ← scaleSum]
  exact Nat.add_le_add (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (now i)))
    (Nat.mul_le_mul_left _ (dotBound xs prior i))

-- A legal half blend cancels. A gate of two and a weight sum of two
-- each exceed radius two, even with inputs confined to {-2, 2}.
theorem depthWitnesses :
    mix 1 1 (fun _ : Nat => 2) ((1, fun _ => -2) :: .nil) 0 = 0 ∧
    2 < ((-1 : Int) * 2 + 2 * (-2)).natAbs ∧
    2 < ((1 : Int) * 2 + 1 * 2).natAbs :=
  ⟨rfl, by decide, by decide⟩

end Guard
#print axioms Guard.ordered
#print axioms Guard.uniqueOffset
#print axioms Guard.indexInjective
#print axioms Guard.cacheInjective
#print axioms Guard.singlePass
#print axioms Guard.secondPass
#print axioms Guard.evictPreserves
#print axioms Guard.staleReload
#print axioms Guard.stablePeer
#print axioms Guard.issueAfterEviction
#print axioms Guard.linearises
#print axioms Guard.noReplay
#print axioms Guard.successfulDrain
#print axioms Guard.numberBound
#print axioms Guard.numberInjective
#print axioms Guard.xorTwice
#print axioms Guard.splitOffset
#print axioms Guard.offsetBound
#print axioms Guard.numberCovers
#print axioms Guard.bankBijection
#print axioms Guard.splitIndex
#print axioms Guard.dispatch
#print axioms Guard.rotate
#print axioms Guard.swizzledWord
#print axioms Guard.tileBound
#print axioms Guard.planeSeparation
#print axioms Guard.naiveFaults
#print axioms Guard.absSub
#print axioms Guard.triangle
#print axioms Guard.absScale
#print axioms Guard.scaleSum
#print axioms Guard.scaleTwice
#print axioms Guard.dotBound
#print axioms Guard.nonExpansive
#print axioms Guard.depthWitnesses
