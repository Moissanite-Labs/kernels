import Lean
import RneFreeAlphabet
/-
Audit of the built environment. This file is a metaprogram, so it imports `Lean`. It is not part of the proof
library, which imports only `Init` and never uses the choice axiom.

It checks:
1. the library modules, their imports, and how many entries each adds to every environment extension;
2. a full list of library constants in both directions: module, name, kind, hints, reducibility, universe parameters,
   exact axiom set, and a 128-bit fingerprint of the type and value;
3. every authored definition and every authored theorem statement against a separate copy written out below, term by
   term, with binder infos, universe levels, reducibility hints, constructors, recursors and projections;
4. the whole text of VerifyAxioms.lean on disk against the ordered list of authored theorems, with no comments allowed;
5. every registered instance with its priority and argument order, with no default instance;
6. no extern, export, initializer or unlisted run-time replacement.
-/

/-! ## Written copies -/
-- binder names are kept for reading, so the unused-name linter is off for the copies
set_option linter.unusedVariables false

-- expected copy: module Transfer
namespace RneFreeExpected
inductive Mode where
  | flat | up | down
  deriving DecidableEq
def R (x : Int) : Int :=
  if x ≤ 0 then x else if x % 4 = 1 then x - 1 else if x % 4 = 3 then x + 1 else x
def run : List Nat → Int → Int
  | [], x => x
  | a :: w, x => run w (R (x + (a : Int)))
def tot : List Nat → Nat
  | [] => 0
  | a :: w => a + tot w
def adv (p : Mode) (a : Nat) : Mode :=
  if a % 4 = 1 then .up else if a % 4 = 3 then .down else
  if a % 4 = 2 then
    match p with
    | .flat => .flat
    | .up => .down
    | .down => .up
  else p
def ex (p : Mode) : List Nat → Mode
  | [] => p
  | a :: u => ex (adv p a) u
def orb : Mode → Nat → Nat
  | .flat, k => k % 4
  | .up, k => 4 + k % 4
  | .down, k => 4 + (k + 3) % 4
def dig (o : Nat) : Nat := if o = 1 ∨ o = 2 then 1 else if o = 5 then 2 else 0
def rst (p : Mode) : List Nat → Nat → Nat
  | [], j => orb p j
  | a :: u, j => if j < a then orb p j else rst (adv p a) u (j - a)
def gain (p : Mode) (x : Int) : Int :=
  match p with
  | .flat => x
  | .up => x + x % 4
  | .down => x - x % 4
def m4_sig : Prop :=
  ∀ (a : Nat),
    a % 4 = 0 ∨ a % 4 = 1 ∨ a % 4 = 2 ∨ a % 4 = 3
def tot_app_sig : Prop :=
  ∀ (u v : List Nat),
    tot (u ++ v) = tot u + tot v
def tot_rev_sig : Prop :=
  ∀ (u : List Nat),
    tot u.reverse = tot u
def ex_app_sig : Prop :=
  ∀ (p : Mode) (u v : List Nat),
    ex p (u ++ v) = ex (ex p u) v
def rst_cons_lt_sig : Prop :=
  ∀ (p : Mode) (a : Nat) (u : List Nat) (j : Nat) (h : j < a),
    rst p (a :: u) j = orb p j
def rst_cons_ge_sig : Prop :=
  ∀ (p : Mode) (a : Nat) (u : List Nat) (j : Nat) (h : a ≤ j),
    rst p (a :: u) j = rst (adv p a) u (j - a)
def rst_lt_sig : Prop :=
  ∀ (p : Mode) (u v : List Nat) (j : Nat) (h : j < tot u),
    rst p (u ++ v) j = rst p u j
def rst_le_sig : Prop :=
  ∀ (p : Mode) (u v : List Nat) (j : Nat) (h : tot u ≤ j),
    rst p (u ++ v) j = rst (ex p u) v (j - tot u)
def rst_ge_sig : Prop :=
  ∀ (p : Mode) (u : List Nat) (j : Nat) (h : tot u ≤ j),
    rst p u j = orb (ex p u) (j - tot u)
def dig_cases_sig : Prop :=
  ∀ (o : Nat),
    ((o = 1 ∨ o = 2) ∧ dig o = 1) ∨ (o = 5 ∧ dig o = 2) ∨
    (o ≠ 1 ∧ o ≠ 2 ∧ o ≠ 5 ∧ dig o = 0)
def R_cases_sig : Prop :=
  ∀ (x : Int),
    (x ≤ 0 ∧ R x = x) ∨ (0 < x ∧ x % 4 = 1 ∧ R x = x - 1) ∨
    (0 < x ∧ x % 4 = 3 ∧ R x = x + 1) ∨ (0 < x ∧ x % 2 = 0 ∧ R x = x)
def R_even_sig : Prop :=
  ∀ (x : Int) (h : 0 ≤ x),
    0 ≤ R x ∧ R x % 2 = 0
def R_nonpos_sig : Prop :=
  ∀ (x : Int) (h : x ≤ 0),
    R x = x
def transition_sig : Prop :=
  ∀ (p : Mode) (a : Nat) (x : Int) (h : 0 ≤ x) (e : x % 2 = 0),
    gain p (R (x+a)) - gain p (R a) = gain (adv p a) x
def upper_sig : Prop :=
  ∀ (w : List Nat) (x : Int) (h : 0 ≤ x) (e : x % 2 = 0),
    run w x = run w 0 + gain (ex .flat w.reverse) x
def dig_eq_sig : Prop :=
  ∀ (p : Mode) (j : Nat),
    gain p (R (j+1)) - gain p (R j) = 2 * (dig (orb p j) : Int)
def run_low_sig : Prop :=
  ∀ (w : List Nat) (x : Int) (h : x + tot w ≤ 0),
    run w x = x + tot w
def digits_sig : Prop :=
  ∀ (w : List Nat) (j : Nat) (h : j < tot w),
    run w ((j:Int) + 1 - tot w) - run w ((j:Int) - tot w)
      = 2 * (dig (rst .flat w.reverse j) : Int)
def Legal (x : Int) : Prop := x ≤ 0 ∨ x % 2 = 0
def SameOn (N : Nat) (w v : List Nat) : Prop :=
  ∀ x : Int, -(N:Int) ≤ x → x ≤ 2 → Legal x → run w x = run v x
def Same (w v : List Nat) : Prop := ∀ x : Int, Legal x → run w x = run v x
def Sig (p : Mode) (u v : List Nat) : Prop :=
  tot u = tot v ∧ ex p u = ex p v ∧ ∀ j, j < tot u → dig (rst p u j) = dig (rst p v j)
def sig_of_same_sig : Prop :=
  ∀ (N : Nat) (w v : List Nat) (hw : tot w ≤ N) (hv : tot v ≤ N) (h : SameOn N w v),
    Sig .flat w.reverse v.reverse
def same_of_sig_sig : Prop :=
  ∀ (w v : List Nat) (h : Sig .flat w.reverse v.reverse),
    Same w v
end RneFreeExpected

-- expected copy: module Patterns
namespace RneFreeExpected
inductive Pattern (A : Nat → Prop) : Prop
  | f1 (z y : Nat) : A z → A y → z ≠ y → z % 4 = 0 → y % 4 = 0 → Pattern A
  | f2 (z a b : Nat) : A z → A a → A b → a ≠ b → z % 4 = 0 → a % 4 ≠ 0 → a % z = b % z → Pattern A
  | f3 (z a b : Nat) : A z → A a → A b → z % 4 = 0 → a % 2 = 1 → b % 4 ≠ 0 → b % 4 ≠ a % 4 → Pattern A
  | f4 (a c b : Nat) : A a → A c → A b → a % 2 = 1 → a ≠ c → c % 4 = a % 4 → b % 4 ≠ 0 →
      b % 4 ≠ a % 4 → Pattern A
  | f5 (a : Nat) : A a → A (2 * a) → a % 2 = 1 → Pattern A
  | f6 (u d e : Nat) : A u → A d → A e → u % 4 = 1 → d % 4 = 3 → e % 4 = 2 →
      (e % (u + d) = (2 * u) % (u + d) ∨ e % (u + d) = (2 * d) % (u + d)) → Pattern A
  | f7 (u d e f : Nat) : A u → A d → A e → A f → u % 4 = 1 → d % 4 = 3 → e % 4 = 2 → f % 4 = 2 →
      e ≠ f → e % (u + d) = f % (u + d) → Pattern A
  | f8 (s d : Nat) : A s → A d → s = 1 ∨ s = 2 → d % 4 = 3 → Pattern A
  | f9 (e f : Nat) : A 1 → A e → A f → e % 4 = 2 → f % 4 = 2 → e ≠ f → Pattern A
  | f10 (u e : Nat) : A 2 → A u → A e → u % 4 = 1 → e % 4 = 2 → e ≠ 2 → Pattern A
def In (A : Nat → Prop) (w : List Nat) : Prop := ∀ a, a ∈ w → A a
def in_nil_sig : Prop :=
  ∀ (A : Nat → Prop),
    In A []
def in_cons_sig : Prop :=
  ∀ {A : Nat → Prop} {a : Nat} {w : List Nat} (h : A a) (k : In A w),
    In A (a :: w)
def in_app_sig : Prop :=
  ∀ {A : Nat → Prop} {u v : List Nat} (h : In A u) (k : In A v),
    In A (u ++ v)
def rep : Nat → List Nat → List Nat
  | 0, _ => []
  | k+1, x => x ++ rep k x
def Fol (p : Mode) : Nat → Mode → List Nat → Prop
  | _, _, [] => True
  | s, q, a :: u => (∀ j, j < a → dig (orb q j) = dig (orb p (s + j))) ∧ Fol p (s + a) (adv q a) u
def fol_dig_sig : Prop :=
  ∀ (p q : Mode) (s : Nat) (u : List Nat) (h : Fol p s q u) (j : Nat) (hj : j < tot u),
    dig (rst q u j) = dig (orb p (s + j))
def fol_app_sig : Prop :=
  ∀ (p q : Mode) (s : Nat) (u v : List Nat) (h : Fol p s q u) (k : Fol p (s + tot u) (ex q u) v),
    Fol p s q (u ++ v)
def rep_facts_sig : Prop :=
  ∀ (p : Mode) (x : List Nat) (hx : tot x % 4 = 0) (e : ex p x = p) (h : ∀ s, s % 4 = 0 → Fol p s p x) (k s : Nat) (hs : s % 4 = 0),
    Fol p s p (rep k x) ∧ ex p (rep k x) = p ∧ tot (rep k x) = k * tot x
def in_rep_sig : Prop :=
  ∀ {A : Nat → Prop} {x : List Nat} (h : In A x) (k : Nat),
    In A (rep k x)
def Coll (A : Nat → Prop) : Prop := ∃ u v, In A u ∧ In A v ∧ u ≠ v ∧ Sig .flat u v
def coll_mk_sig : Prop :=
  ∀ {A : Nat → Prop} (p : Mode) (pre x y : List Nat) (hp : ex .flat pre = p) (ip : In A pre) (ix : In A x) (iy : In A y) (n : x ≠ y) (fx : Fol p 0 p x) (fy : Fol p 0 p y) (t : tot x = tot y) (e : ex p x = ex p y),
    Coll A
def adv0_sig : Prop :=
  ∀ (p : Mode) {a : Nat} (h : a % 4 = 0),
    adv p a = p
def adv1_sig : Prop :=
  ∀ (p : Mode) {a : Nat} (h : a % 4 = 1),
    adv p a = .up
def adv3_sig : Prop :=
  ∀ (p : Mode) {a : Nat} (h : a % 4 = 3),
    adv p a = .down
def adv2f_sig : Prop :=
  ∀ {a : Nat} (h : a % 4 = 2),
    adv .flat a = .flat
def adv2u_sig : Prop :=
  ∀ {a : Nat} (h : a % 4 = 2),
    adv .up a = .down
def adv2d_sig : Prop :=
  ∀ {a : Nat} (h : a % 4 = 2),
    adv .down a = .up
def cmp_sig : Prop :=
  ∀ (q p : Mode) (s a : Nat) (h : (q = .flat ∧ p = .flat ∧ s % 4 = 0) ∨ (q = p ∧ s % 4 = 0) ∨ (p = .up ∧ q = .down ∧ (s % 4 = 3 ∨ (s % 4 = 2 ∧ a = 2) ∨ (s % 4 ≠ 1 ∧ a = 1))) ∨ (p = .down ∧ q = .up ∧ (s % 4 = 1 ∨ (s % 4 ≠ 2 ∧ a = 1))) ∨ (p = q ∧ p = .up ∧ s % 4 ≠ 1 ∧ a = 1) ∨ (p = q ∧ p = .down ∧ s % 4 ≠ 2 ∧ a = 1)),
    ∀ j, j < a → dig (orb q j) = dig (orb p (s + j))
def exists_pre_sig : Prop :=
  ∀ {A : Nat → Prop} (a b : Nat) (ha : A a) (hb : A b) (o : a % 2 = 1) (n0 : b % 4 ≠ 0) (n : b % 4 ≠ a % 4),
    ∃ pre, In A pre ∧ ((a % 4 = 1 ∧ ex .flat pre = .down) ∨ (a % 4 = 3 ∧ ex .flat pre = .up))
def mod_split_sig : Prop :=
  ∀ (a b m : Nat) (h : a % m = b % m),
    ∃ k, b = a + k * m ∨ a = b + k * m
def in1_sig : Prop :=
  ∀ {A : Nat → Prop} {a : Nat} (h : A a),
    In A [a]
def in2_sig : Prop :=
  ∀ {A : Nat → Prop} {a b : Nat} (h : A a) (k : A b),
    In A [a, b]
def coll2_sig : Prop :=
  ∀ {A : Nat → Prop} (z a b k : Nat) (hz : A z) (ha : A a) (hb : A b) (n : a ≠ b) (z0 : z % 4 = 0) (a0 : a % 4 ≠ 0) (e : b = a + k * z),
    Coll A
def pair_facts_sig : Prop :=
  ∀ (u d : Nat) (hu : u % 4 = 1) (hd : d % 4 = 3) (k : Nat),
    (Fol .up 0 .up (rep k [d, u]) ∧ ex .up (rep k [d, u]) = .up ∧ tot (rep k [d, u]) = k * (u + d)) ∧
    (Fol .down 0 .down (rep k [u, d]) ∧ ex .down (rep k [u, d]) = .down ∧ tot (rep k [u, d]) = k * (u + d))
def km4_sig : Prop :=
  ∀ (u d k : Nat) (hu : u % 4 = 1) (hd : d % 4 = 3),
    k * (u + d) % 4 = 0
def coll7_sig : Prop :=
  ∀ {A : Nat → Prop} (u d e f k : Nat) (hu : A u) (hd : A d) (he : A e) (hf : A f) (u1 : u % 4 = 1) (d3 : d % 4 = 3) (e2 : e % 4 = 2) (f2 : f % 4 = 2) (n : e ≠ f) (h : f = e + k * (u + d)),
    Coll A
def coll6d_sig : Prop :=
  ∀ {A : Nat → Prop} (u d e k : Nat) (hu : A u) (hd : A d) (he : A e) (u1 : u % 4 = 1) (d3 : d % 4 = 3) (e2 : e % 4 = 2) (h : e = 2 * d + k * (u + d) ∨ 2 * d = e + k * (u + d)),
    Coll A
def coll6u_sig : Prop :=
  ∀ {A : Nat → Prop} (u d e k : Nat) (hu : A u) (hd : A d) (he : A e) (u1 : u % 4 = 1) (d3 : d % 4 = 3) (e2 : e % 4 = 2) (h : e = 2 * u + k * (u + d) ∨ 2 * u = e + k * (u + d)),
    Coll A
def swap_sig : Prop :=
  ∀ {A : Nat → Prop} (p : Mode) (pre : List Nat) (a b : Nat) (ip : In A pre) (hp : ex .flat pre = p) (ha : A a) (hb : A b) (n : a ≠ b) (h : (a % 4 = 0 ∧ b % 4 = 0) ∨ (p = .down ∧ b % 4 = 1 ∧ (a % 4 = 0 ∨ a % 4 = 1)) ∨ (p = .up ∧ b % 4 = 3 ∧ (a % 4 = 0 ∨ a % 4 = 3))),
    Coll A
def coll_of_pattern_sig : Prop :=
  ∀ {A : Nat → Prop} (P : Pattern A),
    Coll A
end RneFreeExpected

-- expected copy: module LocalState
namespace RneFreeExpected
def Pv (j o d0 d1 d2 x : Nat) : Prop :=
  (j = 0 → x = 0) ∧ (j ≠ 0 → o = 0 → d0 = 1 → x = 1) ∧ (j ≠ 0 → o = 0 → d0 ≠ 1 → x = 3) ∧
  (o = 1 → x = 0) ∧ (o = 2 → x = 1) ∧ (o = 3 → x = 2) ∧
  (j ≠ 0 → o = 4 → d1 ≠ 0 → x = 7) ∧ (j ≠ 0 → o = 4 → d2 = 2 → x = 7) ∧
  (j ≠ 0 → o = 4 → d1 = 0 → d2 = 1 → x = 0) ∧ (j ≠ 0 → o = 4 → d1 = 0 → d2 = 0 → x = 4) ∧
  (o = 5 → x = 4) ∧ (o = 6 → x = 5) ∧
  (o = 7 → d0 = 1 → x = 2) ∧ (o = 7 → d0 = 2 → x = 5) ∧ (o = 7 → d0 = 0 → x = 6) ∧ o < 8 ∧ d0 < 3 ∧ d2 < 3
def pv_fun_sig : Prop :=
  ∀ {j o d0 d1 d2 x y : Nat} (h : Pv j o d0 d1 d2 x) (k : Pv j o d0 d1 d2 y),
    x = y
def adv_cases_sig : Prop :=
  ∀ (q : Mode) (a : Nat),
    (a % 4 = 0 ∧ adv q a = q) ∨ (a % 4 = 1 ∧ adv q a = .up) ∨ (a % 4 = 3 ∧ adv q a = .down) ∨
    (a % 4 = 2 ∧ q = .flat ∧ adv q a = .flat) ∨ (a % 4 = 2 ∧ q = .up ∧ adv q a = .down) ∨
    (a % 4 = 2 ∧ q = .down ∧ adv q a = .up)
def Loc (s : Nat → Nat) : Prop :=
  ∀ j, Pv j (s (j+1)) (dig (s j)) (dig (s (j-1))) (dig (s (j-2))) (s j)
def snoc_vals_sig : Prop :=
  ∀ (w : List Nat) (a : Nat),
    (∀ j, j < tot w + a → rst .flat (a :: w).reverse j = rst .flat w.reverse j) ∧
    (∀ j, tot w + a ≤ j → rst .flat (a :: w).reverse j
        = orb (adv (ex .flat w.reverse) a) (j - (tot w + a))) ∧
    (∀ j, tot w ≤ j → rst .flat w.reverse j = orb (ex .flat w.reverse) (j - tot w))
end RneFreeExpected

-- expected copy: module LocalLarge
namespace RneFreeExpected
def pv_ne_sig : Prop :=
  ∀ {j o d0 d1 d2 x : Nat} (h : j ≠ 0) (k : Pv 1 o d0 d1 d2 x),
    Pv j o d0 d1 d2 x
def orb_per_sig : Prop :=
  ∀ (q : Mode) (m k : Nat),
    orb q (4 * m + k) = orb q k
def adv_per_sig : Prop :=
  ∀ (q : Mode) (m k : Nat),
    adv q (4 * m + k) = adv q k
def split3_sig : Prop :=
  ∀ (a : Nat) (h : 3 ≤ a),
    ∃ m r, a = 4 * m + r ∧ (r = 3 ∨ r = 4 ∨ r = 5 ∨ r = 6)
def cut_at_sig : Prop :=
  ∀ (q : Mode) (a j : Nat) (h : 3 ≤ a) (hj : j ≠ 0),
    Pv j (orb (adv q a) 0) (dig (orb q (a-1))) (dig (orb q (a-2))) (dig (orb q (a-3))) (orb q (a-1)) ∧
    Pv j (orb (adv q a) 1) (dig (orb (adv q a) 0)) (dig (orb q (a-1))) (dig (orb q (a-2))) (orb (adv q a) 0)
def loc3_sig : Prop :=
  ∀ (w : List Nat) (h : ∀ a, a ∈ w → 3 ≤ a),
    Loc (rst .flat w.reverse)
end RneFreeExpected

-- expected copy: module LocalSmall
namespace RneFreeExpected
def ex_class1_sig : Prop :=
  ∀ (w : List Nat) (h : ∀ a, a ∈ w → a % 4 = 0 ∨ a % 4 = 1) (p : Mode) (hp : p ≠ .down),
    ex p w ≠ .down
def ex_class2_sig : Prop :=
  ∀ (w : List Nat) (h : ∀ a, a ∈ w → a % 4 = 0 ∨ a % 4 = 2),
    ex .flat w = .flat
def rel1_sig : Prop :=
  ∀ (w : List Nat) (h : ∀ a, a ∈ w → 0 < a ∧ (a % 4 = 0 ∨ a % 4 = 1)),
    rst .flat w.reverse 0 = 0 ∧ ∀ j, (rst .flat w.reverse (j+1), rst .flat w.reverse j) ∈
      [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)]
def pv1_sig : Prop :=
  ∀ {j o x y z : Nat} (h : j ≠ 0) (r0 : (o, x) ∈ [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)]) (r1 : (x, y) ∈ [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)]) (r2 : (y = 0 ∧ z = 0 ∧ x ≠ 0 ∧ x ≠ 7) ∨ (y, z) ∈ [(1,0),(2,1),(3,2),(0,3),(5,4),(6,5),(7,6),(4,7),(4,0),(4,4)]),
    Pv j o (dig x) (dig y) (dig z) x
def loc1_sig : Prop :=
  ∀ (w : List Nat) (h : ∀ a, a ∈ w → 0 < a ∧ (a % 4 = 0 ∨ a % 4 = 1)),
    Loc (rst .flat w.reverse)
def pv2_sig : Prop :=
  ∀ {j o x y z : Nat} (h : (j = 0 ∧ x = 0) ∨ j ≠ 0) (r0 : (o, x) ∈ [(1,0),(2,1),(3,2),(0,3),(0,1)]),
    Pv j o (dig x) (dig y) (dig z) x
def loc2_sig : Prop :=
  ∀ (w : List Nat) (h : ∀ a, a ∈ w → 0 < a ∧ (a % 4 = 0 ∨ a % 4 = 2)),
    Loc (rst .flat w.reverse)
end RneFreeExpected

-- expected copy: module Decode
namespace RneFreeExpected
def sync_sig : Prop :=
  ∀ (u v : List Nat) (hu : Loc (rst .flat u)) (hv : Loc (rst .flat v)) (S : Sig .flat u v),
    ∀ j, rst .flat u j = rst .flat v j
def Sil (p : Mode) (a : Nat) : Prop := orb (adv p a) 0 = orb p a
def sil_iff_sig : Prop :=
  ∀ (p : Mode) (a : Nat),
    Sil p a ↔ a % 4 = 0 ∨ (p = .up ∧ a % 4 = 3) ∨ (p = .down ∧ a % 4 = 1)
def Path (p : Mode) : Nat → Mode → List Nat → Prop
  | _, _, [] => True
  | s, q, a :: u => orb (adv q a) 0 = orb p (s + a) ∧ Path p (s + a) (adv q a) u
def orb_shift_sig : Prop :=
  ∀ (p q : Mode) (s k : Nat) (h : orb q 0 = orb p s),
    orb q k = orb p (s + k)
def orb0_inj_sig : Prop :=
  ∀ (p q : Mode) (h : orb p 0 = orb q 0),
    p = q
def rst_zero_sig : Prop :=
  ∀ (p : Mode) (u : List Nat) (h : ∀ a, a ∈ u → 0 < a),
    rst p u 0 = orb p 0
def walk_sig : Prop :=
  ∀ (p : Mode) (b : Nat) (nb : ¬ Sil p b) (t : List Nat) (q : Mode) (s : Nat) (pos : ∀ a, a ∈ t → 0 < a) (sb : s < b) (len : b ≤ s + tot t) (st : orb q 0 = orb p s) (lo : ∀ j, s + j < b → rst q t j = orb p (s + j)) (hi : rst q t (b - s) = orb (adv p b) 0),
    ∃ pre c rest, t = pre ++ c :: rest ∧ Path p s q pre ∧ s + tot pre + c = b ∧
      adv (ex q pre) c = adv p b
def decode_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (Q : Mode → Prop) (cl : ∀ p a, Q p → A a → Q (adv p a)) (UI : ∀ p a b, Q p → A a → A b → Sil p a → Sil p b → a = b) (K : ∀ p b pre c, Q p → A b → In A pre → A c → 0 < tot pre → Path p 0 p pre → tot pre + c = b → adv (ex p pre) c = adv p b → False) (u v : List Nat) (p : Mode) (hp : Q p) (iu : In A u) (iv : In A v) (T : tot u = tot v) (S : ∀ j, rst p u j = rst p v j),
    u = v
end RneFreeExpected

-- expected copy: module SmallLetters
namespace RneFreeExpected
def DEq (p : Mode) (u v : List Nat) : Prop := tot u = tot v ∧ ∀ j, j < tot u → dig (rst p u j) = dig (rst p v j)
def dig0_sig : Prop :=
  ∀ (p : Mode) (u : List Nat) (h : ∀ a, a ∈ u → 0 < a),
    dig (rst p u 0) = 0
def deq_tail_sig : Prop :=
  ∀ {p : Mode} {a : Nat} {u v : List Nat} (h : DEq p (a::u) (a::v)),
    DEq (adv p a) u v
def two_sig : Prop :=
  ∀ (s b : Nat) (s0 : 0 < s) (b0 : 0 < b) (X : ∀ p u v, In (fun x => x = s ∨ x = b) u → In (fun x => x = s ∨ x = b) v → DEq p (s::u) (b::v) → False) (u v : List Nat) (p : Mode) (iu : In (fun x => x = s ∨ x = b) u) (iv : In (fun x => x = s ∨ x = b) v) (h : DEq p u v),
    u = v
def clash1_sig : Prop :=
  ∀ (e : Nat) (e2 : e % 4 = 2) (e6 : 6 ≤ e) (p : Mode) (u v : List Nat) (iu : In (fun x => x = 1 ∨ x = e) u) (iv : In (fun x => x = 1 ∨ x = e) v) (h : DEq p (1::u) (e::v)),
    False
def run2_sig : Prop :=
  ∀ (b : Nat) (b1 : b % 4 = 1) (b5 : 5 ≤ b),
    ∀ (n : Nat) (t : List Nat) (s : Nat), t.length ≤ n →
    In (fun x => x = 2 ∨ x = b) t → s % 4 = 0 → s < b → b < s + tot t → (s = 0 → ∃ t', t = 2 :: t') →
    (∀ j, s + j < b → dig (rst .up t j) = dig (orb .up (s + j))) → dig (rst .up t (b - s)) = 0 → False
def clash2_sig : Prop :=
  ∀ (b : Nat) (b1 : b % 4 = 1) (b5 : 5 ≤ b) (p : Mode) (u v : List Nat) (iu : In (fun x => x = 2 ∨ x = b) u) (iv : In (fun x => x = 2 ∨ x = b) v) (h : DEq p (2::u) (b::v)),
    False
end RneFreeExpected

-- expected copy: module ResidueClasses
namespace RneFreeExpected
def Q1 (r : Nat) (p : Mode) : Prop := (r = 1 → p ≠ .down) ∧ (r = 3 → p ≠ .up) ∧ (r = 2 → p = .flat)
def path1_sig : Prop :=
  ∀ (A : Nat → Prop) (r : Nat) (cls : ∀ a, A a → a % 4 = 0 ∨ a % 4 = r) (uz : ∀ a b, A a → A b → a % 4 = 0 → b % 4 = 0 → a = b) (p : Mode) (q1 : Q1 r p) (pre : List Nat) (s : Nat) (hs : s % 4 = 0) (ip : In A pre) (h : Path p s p pre),
    ex p pre = p ∧ (tot pre = 0 ∨ ∃ z k, A z ∧ z % 4 = 0 ∧ tot pre = k * z)
def decode1_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A) (r : Nat) (hr : r = 1 ∨ r = 2 ∨ r = 3) (cls : ∀ a, A a → a % 4 = 0 ∨ a % 4 = r) (u v : List Nat) (iu : In A u) (iv : In A v) (T : tot u = tot v) (S : ∀ j, rst .flat u j = rst .flat v j),
    u = v
def path2u_sig : Prop :=
  ∀ (A : Nat → Prop) (nz : ∀ a, A a → a % 4 ≠ 0) (uu : ∀ a b, A a → A b → a % 4 = 1 → b % 4 = 1 → a = b) (ud : ∀ a b, A a → A b → a % 4 = 3 → b % 4 = 3 → a = b) (pre : List Nat),
    ∀ (s : Nat) (q : Mode), In A pre → Path .up s q pre →
    ((q = .up ∧ (s = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s = k * (u + d))) ∨
     (q = .down ∧ ∃ d, A d ∧ d % 4 = 3 ∧ (s = d ∨ ∃ u k, A u ∧ u % 4 = 1 ∧ s = k * (u + d) + d))) →
    (let q' := ex q pre; let s' := s + tot pre
     (q' = .up ∧ (s' = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s' = k * (u + d))) ∨
     (q' = .down ∧ ∃ d, A d ∧ d % 4 = 3 ∧ (s' = d ∨ ∃ u k, A u ∧ u % 4 = 1 ∧ s' = k * (u + d) + d)))
def path2d_sig : Prop :=
  ∀ (A : Nat → Prop) (nz : ∀ a, A a → a % 4 ≠ 0) (uu : ∀ a b, A a → A b → a % 4 = 1 → b % 4 = 1 → a = b) (ud : ∀ a b, A a → A b → a % 4 = 3 → b % 4 = 3 → a = b) (pre : List Nat),
    ∀ (s : Nat) (q : Mode), In A pre → Path .down s q pre →
    ((q = .down ∧ (s = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s = k * (u + d))) ∨
     (q = .up ∧ ∃ u, A u ∧ u % 4 = 1 ∧ (s = u ∨ ∃ d k, A d ∧ d % 4 = 3 ∧ s = k * (u + d) + u))) →
    (let q' := ex q pre; let s' := s + tot pre
     (q' = .down ∧ (s' = 0 ∨ ∃ u d k, A u ∧ A d ∧ u % 4 = 1 ∧ d % 4 = 3 ∧ s' = k * (u + d))) ∨
     (q' = .up ∧ ∃ u, A u ∧ u % 4 = 1 ∧ (s' = u ∨ ∃ d k, A d ∧ d % 4 = 3 ∧ s' = k * (u + d) + u)))
def adv_eq_up_sig : Prop :=
  ∀ (p : Mode) (a : Nat) (h : a % 4 ≠ 0),
    adv p a = .up ↔ a % 4 = 1 ∨ (a % 4 = 2 ∧ p = .down)
def adv_eq_down_sig : Prop :=
  ∀ (p : Mode) (a : Nat) (h : a % 4 ≠ 0),
    adv p a = .down ↔ a % 4 = 3 ∨ (a % 4 = 2 ∧ p = .up)
def decode2_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A) (nz : ∀ a, A a → a % 4 ≠ 0) (uu : ∀ a b, A a → A b → a % 4 = 1 → b % 4 = 1 → a = b) (ud : ∀ a b, A a → A b → a % 4 = 3 → b % 4 = 3 → a = b) (u v : List Nat) (iu : In A u) (iv : In A v) (T : tot u = tot v) (S : ∀ j, rst .flat u j = rst .flat v j),
    u = v
end RneFreeExpected

-- expected copy: module Upward
namespace RneFreeExpected
def Pattern.mono_sig : Prop :=
  ∀ {A B : Nat → Prop} (h : ∀ a, A a → B a) (P : Pattern A),
    Pattern B
def sig_inj_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP0 : ¬ Pattern A) (w v : List Nat) (iw : In A w) (iv : In A v) (S : Sig .flat w.reverse v.reverse),
    w = v
def Free (A : Nat → Prop) : Prop := ∀ w v, In A w → In A v → Same w v → w = v
def window_recovers_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A) (N : Nat) (w v : List Nat) (iw : In A w) (iv : In A v) (hw : tot w ≤ N) (hv : tot v ≤ N) (h : SameOn N w v),
    w = v
def R_legal_sig : Prop :=
  ∀ (x : Int),
    Legal (R x)
def run_legal_sig : Prop :=
  ∀ (w : List Nat) (x : Int) (h : Legal x),
    Legal (run w x)
def run_app_sig : Prop :=
  ∀ (w v : List Nat) (x : Int),
    run (w ++ v) x = run v (run w x)
def app_split_sig : Prop :=
  ∀ (w v x y : List Nat) (pw : ∀ a, a ∈ w → 0 < a) (pv : ∀ a, a ∈ v → 0 < a) (h : w ++ x = v ++ y) (t : tot w = tot v),
    w = v
def same_tot_sig : Prop :=
  ∀ (w v : List Nat) (h : Same w v),
    tot w = tot v
def equal_length_collision_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (P : Pattern A),
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ Same w v
def free_iff_no_pattern_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a),
    Free A ↔ ¬ Pattern A
def free_iff_equal_length_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a),
    (∀ w v, In A w → In A v → w.length = v.length → Same w v → w = v) ↔ ¬ Pattern A
def message_injective_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A) {M : Type} (enc : List Nat → M) (dec : M → Int → Int) (ok : ∀ w, In A w → ∀ x, Legal x → dec (enc w) x = run w x) (w v : List Nat) (iw : In A w) (iv : In A v) (h : enc w = enc v),
    w = v
def fl (B N : Int) : Int :=
  if N ≤ B then N else if N % 2 = 0 then N else if (N / 2) % 2 = 0 then N - 1 else N + 1
def fl_spec_sig : Prop :=
  ∀ (B N : Int) (h : B < N),
    fl B N % 2 = 0 ∧ -1 ≤ fl B N - N ∧ fl B N - N ≤ 1 ∧
    (N % 2 = 1 → (fl B N / 2) % 2 = 0)
def serial (B : Int) : List Nat → Int → Int
  | [], s => s
  | a :: w, s => serial B w (fl B (s + a))
def serial_eq_run_sig : Prop :=
  ∀ (B : Int) (hB : B % 4 = 0) (w : List Nat) (x : Int),
    serial B w (B + x) = B + run w x
def fp32_witness_sig : Prop :=
  serial 16777216 (rep 16 [3, 5]) (16777216 - 122) = 16777220 ∧
    serial 16777216 (rep 16 [5, 3]) (16777216 - 122) = 16777224
def four_letter_obstruction_sig : Prop :=
  Pattern (fun a => a = 5 ∨ a = 7 ∨ a = 6 ∨ a = 18)
end RneFreeExpected

-- expected copy: module OddDouble
namespace RneFreeExpected.Double
def Pair (a x : Nat) := x = a ∨ x = 2*a
def J (a : Nat) (p : Mode) : Prop :=
  (p = .down ∧ a % 4 = 1) ∨ (p = .up ∧ a % 4 = 3)
instance decJ (a : Nat) (p : Mode) : Decidable (J a p) := by unfold J; infer_instance
def norm (a : Nat) (p : Mode) : List Nat → List Nat
  | [] => []
  | x::u => if x = 2*a ∧ J a p then a::a::norm a (adv p x) u
    else x::norm a (adv p x) u
def Reduced (a : Nat) (p : Mode) : List Nat → Prop
  | [] => True
  | x::u => (x = a ∨ (x = 2*a ∧ ¬ J a p)) ∧ Reduced a (adv p x) u
def phase_sig : Prop :=
  ∀ {a : Nat} {p : Mode} (j : J a p),
    adv (adv p a) a = adv p (2*a) ∧ orb (adv p a) 0 = orb p a
def reduced_sig : Prop :=
  ∀ {a : Nat} {w : List Nat} (hw : In (Pair a) w) (p : Mode),
    Reduced a p (norm a p w)
def preserves_sig : Prop :=
  ∀ (a : Nat) (p : Mode) (u : List Nat),
    Sig p u (norm a p u)
def sample_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (p : Mode) (u : List Nat) (h : Reduced a p u) (k : Nat) (lt : k < a),
    rst p u k = orb p k
def distinct_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (p : Mode) (u v : List Nat) (h : Reduced a (adv p a) u) (n : ¬ J a p) (d : DEq p (a::u) (2*a::v)),
    False
def unique_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (p : Mode) (u v : List Nat) (l : Reduced a p u) (r : Reduced a p v) (d : DEq p u v),
    u = v
def same_iff_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (w v : List Nat) (hw : In (Pair a) w.reverse) (hv : In (Pair a) v.reverse),
    Same w v ↔ norm a .flat w.reverse = norm a .flat v.reverse
end RneFreeExpected.Double

-- expected copy: module Lengths
namespace RneFreeExpected.Double
def bonus (a : Nat) (p : Mode) (x : Nat) (u : List Nat) :=
  if J a p ∧ x = a ∧ u.head? = some a then 1 else 0
def slots (a : Nat) (p : Mode) : List Nat → Nat
  | [] => 0
  | x::u => slots a (adv p x) u + bonus a p x u
def extend_sig : Prop :=
  ∀ (m n s t : Nat) (h : m ≤ n ∧ n ≤ m+s),
    (m+1 ≤ n+2 ∧ n+2 ≤ m+1+(s+t+1)) ∧ (m+1 ≤ n+1 ∧ n+1 ≤ m+1+(s+t))
def bounds_sig : Prop :=
  ∀ (a : Nat) (p : Mode) (u : List Nat),
    u.length ≤ (norm a p u).length ∧
    (norm a p u).length ≤ u.length + slots a p (norm a p u)
def disjoint_sig : Prop :=
  ∀ {a : Nat} {p : Mode} (j : J a p),
    ¬ J a (adv p a)
def Spells (a : Nat) (p : Mode) (v : List Nat) (k : Nat) : Prop :=
  ∃ u, In (Pair a) u ∧ norm a p u = v ∧ u.length + k = v.length
def spell_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (b : Nat) (p : Mode) (v : List Nat) (lim : v.length ≤ b) (r : Reduced a p v) (k : Nat) (hk : k ≤ slots a p v),
    Spells a p v k
def image_iff_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (p : Mode) (v : List Nat) (n : Nat),
    (∃ u, In (Pair a) u ∧ u.length = n ∧ norm a p u = v) ↔
     Reduced a p v ∧ n ≤ v.length ∧ v.length ≤ n + slots a p v
end RneFreeExpected.Double

-- expected copy: module Count
namespace RneFreeExpected.Double
abbrev W := List Nat
def Has (P : W → Prop) (n : Nat) : Prop :=
  ∃ l : List W, l.Nodup ∧ l.length = n ∧ ∀ w, w ∈ l ↔ P w
def Pre (a : Nat) (P : W → Prop) (w : W) := ∃ v, P v ∧ w = a::v
def Has.pre_sig : Prop :=
  ∀ {P : W → Prop} {n : Nat} (h : Has P n) (a : Nat),
    Has (Pre a P) n
def Has.cast_sig : Prop :=
  ∀ {P Q : W → Prop} {n : Nat} (h : Has P n) (eq : ∀ w, Q w ↔ P w),
    Has Q n
def Has.join_sig : Prop :=
  ∀ {P Q R : W → Prop} {n m : Nat} (h : Has P n) (g : Has Q m) (no : ∀ w, P w → Q w → False) (eq : ∀ w, R w ↔ P w ∨ Q w),
    Has R (n+m)
def Has.two_sig : Prop :=
  ∀ {P Q R : W → Prop} {n m a : Nat} (h : Has P n) (g : Has Q m) (odd : a%2=1) (eq : ∀ w, R w ↔ Pre a P w ∨ Pre (2*a) Q w),
    Has R (n+m)
def I (a : Nat) (p : Mode) (n : Nat) (w : W) :=
  Reduced a p w ∧ n ≤ w.length ∧ w.length ≤ n + slots a p w
def Exact (a : Nat) (p : Mode) (n : Nat) (w : W) :=
  Reduced a p w ∧ w.length = n
def K (a : Nat) (p : Mode) (n : Nat) (w : W) :=
  I a p n w ∧ (w.head? = some a → w.length = n)
def step_sig : Prop :=
  ∀ {a n : Nat} {p : Mode} (nj : ¬ J a p) (x : Nat) (w : W),
    I a p (n+1) (x::w) ↔ Pair a x ∧ I a (adv p x) n w
def branch_sig : Prop :=
  ∀ {a n : Nat} {p : Mode} (nj : ¬ J a p) (w : W),
    I a p (n+1) w ↔ Pre a (I a (adv p a) n) w ∨ Pre (2*a) (I a (adv p (2*a)) n) w
def exactBranch_sig : Prop :=
  ∀ {a n : Nat} {p : Mode} (nj : ¬ J a p) (w : W),
    Exact a p (n+1) w ↔ Pre a (Exact a (adv p a) n) w ∨ Pre (2*a) (Exact a (adv p (2*a)) n) w
def pending_sig : Prop :=
  ∀ {a n : Nat} {p : Mode} (odd : a%2=1) (nj : ¬ J a p) (w : W),
    K a p (n+1) w ↔ Pre a (Exact a (adv p a) n) w ∨ Pre (2*a) (I a (adv p (2*a)) n) w
def locked_sig : Prop :=
  ∀ {a n : Nat} {p : Mode} (j : J a p) (w : W),
    Exact a p (n+1) w ↔ Pre a (Exact a (adv p a) n) w
def fork_sig : Prop :=
  ∀ {a n : Nat} {p : Mode} (j : J a p) (w : W),
    I a p (n+1) w ↔ Pre a (K a (adv p a) n) w ∨ Pre a (Pre a (I a (adv p (2*a)) n)) w
end RneFreeExpected.Double
namespace RneFreeExpected.Double
structure Six where
  f : Nat
  h : Nat
  j : Nat
  k : Nat
  l : Nat
  m : Nat
def counts : Nat → Six
  | 0 => ⟨1,1,1,1,1,1⟩
  | n+1 =>
    let c := counts n
    ⟨c.h+c.f,c.h+c.j,c.k+c.h,c.l+c.j,c.l+c.m,c.l⟩
def one_sig : Prop :=
  ∀ {P : W → Prop} (z : P []) (t : ∀ w, P w → w.length = 0),
    Has P 1
def initI_sig : Prop :=
  ∀ {a : Nat} (odd : a%2=1) (p : Mode) (w : W) (h : I a p 0 w),
    w.length = 0
def six_sig : Prop :=
  ∀ {a : Nat} (odd : a%2=1) (p q : Mode) (p0 : ¬ J a p) (q0 : J a q) (fa : adv .flat a = p) (pa : adv p a = p) (qa : adv q a = p) (pb : adv p (2*a) = q) (qb : adv q (2*a) = p) (n : Nat),
    Has (I a .flat n) (counts n).f ∧ Has (I a p n) (counts n).h ∧
    Has (I a q n) (counts n).j ∧ Has (K a p n) (counts n).k ∧
    Has (Exact a p n) (counts n).l ∧ Has (Exact a q n) (counts n).m
def count_sig : Prop :=
  ∀ {a : Nat} (odd : a%2=1) (n : Nat),
    Has (fun v => ∃ u, In (Pair a) u ∧ u.length = n ∧ norm a .flat u = v) (counts n).f
def examples_sig : Prop :=
  (counts 6).f = 63 ∧ (counts 32).f = 507030013 ∧
    (counts 64).f = 79600155148395216
end RneFreeExpected.Double

-- expected copy: module Series
namespace RneFreeExpected.Double
def C (n : Nat) : Nat := (counts n).f
def recurrence_sig : Prop :=
  ∀ (n : Nat),
    C (n+6) + 6*C (n+3) + C n = 3*C (n+5) + 3*C (n+2) + 2*C (n+1)
def initial_sig : Prop :=
  [C 0,C 1,C 2,C 3,C 4,C 5] = [1,2,4,8,16,32]
def Words (a n : Nat) (w : W) := In (Pair a) w ∧ w.length = n
def label (a : Nat) (w : W) := norm a .flat w.reverse
def labels_sig : Prop :=
  ∀ {a : Nat} (odd : a%2=1) (n : Nat),
    Has (fun v => ∃ w, Words a n w ∧ label a w = v) (C n) ∧
    ∀ w u, Words a n w → Words a n u → (Same w u ↔ label a w = label a u)
end RneFreeExpected.Double

-- expected copy: module Window
namespace RneFreeExpected
def Safe (B : Int) : List Nat → Int → Prop
  | [], s => B ≤ 2*s ∧ s < 2*B
  | a::w,s => B ≤ 2*s ∧ B ≤ 2*(s+a) ∧ s+a < 2*B ∧ Safe B w (fl B (s+a))
def safe_sig : Prop :=
  ∀ (B : Int) (w : List Nat) (s : Int) (lo : B ≤ 2*s) (hi : s + tot w + w.length < 2*B),
    Safe B w s
def safe_window_sig : Prop :=
  ∀ (B : Int) (N n : Nat) (low : 2*(N:Int) ≤ B) (high : 2+(N:Int)+n < B) (w : List Nat) (t : tot w ≤ N) (l : w.length ≤ n) (x : Int) (h : -(N:Int) ≤ x) (u : x ≤ 2),
    Safe B w (B+x)
def Window (B : Int) (N : Nat) (w v : List Nat) : Prop :=
  ∀ x : Int, -(N:Int) ≤ x → x ≤ 2 → Legal x → serial B w (B+x) = serial B v (B+x)
def window_iff_sig : Prop :=
  ∀ (B : Int) (hB : B%4=0) (N : Nat) (w v : List Nat) (tw : tot w ≤ N) (tv : tot v ≤ N),
    Window B N w v ↔ Same w v
def fixed_injective_sig : Prop :=
  ∀ (B : Int) (hB : B%4=0) (N n : Nat) (A : Nat → Prop) (pos : ∀ a, A a → 0<a) (np : ¬ Pattern A) {M : Type} (enc : List Nat → M) (dec : M → Int → Int) (ok : ∀ w, In A w → tot w ≤ N → w.length = n → ∀ x : Int, -(N:Int) ≤ x → x ≤ 2 → Legal x → dec (enc w) (B+x) = serial B w (B+x)) (w v : List Nat) (iw : In A w) (iv : In A v) (tw : tot w ≤ N) (tv : tot v ≤ N) (lw : w.length = n) (lv : v.length = n) (same : enc w = enc v),
    w = v
def Four (a : Nat) := a=5 ∨ a=6 ∨ a=7 ∨ a=18
def proper_free_sig : Prop :=
  ∀ (A : Nat → Prop) (sub : ∀ a, A a → Four a) (miss : ¬ (A 5 ∧ A 6 ∧ A 7 ∧ A 18)),
    Free A
def four_collision_sig : Prop :=
  Same [6,5,7,5] [18,5]
end RneFreeExpected

-- expected copy: module Downward
namespace RneFreeExpected.Neg
def nrun : List Nat → Int → Int
  | [], x => x
  | b :: w, x => nrun w (R (x - (b : Int)))
def cor (w : List Nat) (x : Int) : Int := nrun w x - x + tot w
def nrun_low_sig : Prop :=
  ∀ (w : List Nat) (x : Int) (h : x ≤ 0),
    nrun w x = x - tot w
def cor_low_sig : Prop :=
  ∀ (w : List Nat) (x : Int) (h : x ≤ 0),
    cor w x = 0
def cor_cons_sig : Prop :=
  ∀ (b : Nat) (w : List Nat) (x : Int),
    cor (b :: w) x = R (x - b) - (x - b) + cor w (R (x - b))
def cor_le_sig : Prop :=
  ∀ (b : Nat) (w : List Nat) (x : Int) (h : x ≤ b),
    cor (b :: w) x = 0
def R_e_sig : Prop :=
  ∀ (x : Int) (h : x % 2 = 0),
    R x = x
def R_1_sig : Prop :=
  ∀ (x : Int) (h : 0 < x) (k : x % 4 = 1),
    R x = x - 1
def R_3_sig : Prop :=
  ∀ (x : Int) (h : 0 < x) (k : x % 4 = 3),
    R x = x + 1
def cor_even_sig : Prop :=
  ∀ (e : Nat) (w : List Nat) (x : Int) (he : e % 2 = 0) (hx : x % 2 = 0),
    cor (e :: w) x = cor w (x - e)
def cor_dn_sig : Prop :=
  ∀ (b : Nat) (w : List Nat) (x : Int) (h : (b:Int) < x) (k : (x - b) % 4 = 1),
    cor (b :: w) x = -1 + cor w (x - b - 1)
def cor_up_sig : Prop :=
  ∀ (b : Nat) (w : List Nat) (x : Int) (h : (b:Int) < x) (k : (x - b) % 4 = 3),
    cor (b :: w) x = 1 + cor w (x - b + 1)
def cor_one_sig : Prop :=
  ∀ (b : Nat) (w : List Nat) (x : Int) (h : x = b + 1),
    cor (b :: w) x = -1
def cor_three_sig : Prop :=
  ∀ (b : Nat) (w : List Nat) (x : Int) (h : x = b + 3),
    cor (b :: w) x = 1 + cor w 4
inductive NPattern (A : Nat → Prop) : Prop
  | n1 (e f : Nat) : A e → A f → e ≠ f → e % 2 = 0 → f % 2 = 0 → NPattern A
  | n2 (e a b : Nat) : A e → A a → A b → e % 2 = 0 → a % 2 = 1 → b % 2 = 1 → a < b → (b - a) % e = 0 → NPattern A
  | n3 (e u : Nat) : A 3 → A e → A u → e % 4 = 0 → u % 4 = 1 → NPattern A
  | n4 (e : Nat) : A 3 → A e → e % 4 = 2 → NPattern A
  | n5 : A 1 → A 2 → NPattern A
  | n6 (u v : Nat) : A 3 → A u → A v → u ≠ v → u % 4 = 1 → v % 4 = 1 → NPattern A
  | n7 (u a b : Nat) : A 3 → A u → A a → A b → u % 4 = 1 → a % 4 = 3 → b % 4 = 3 → a < b →
      (b - a) % (u + 3) = 0 → NPattern A
def Ph (p : Int) (w v : List Nat) : Prop := ∀ x : Int, 0 ≤ x → x % 4 = p → cor w x = cor v x
def ph_tail_sig : Prop :=
  ∀ {p : Int} (hp : p = 0 ∨ p = 2) {b : Nat} (hb : b % 2 = 1) {w v : List Nat} (h : Ph p (b :: w) (b :: v)),
    Ph 0 w v
def pw : Nat → Nat → List Nat → List Nat
  | 0, _, w => w
  | k+1, e, w => e :: pw k e w
def cor_pw_sig : Prop :=
  ∀ (k e : Nat) (w : List Nat) (x : Int) (he : e % 2 = 0) (hx : x % 2 = 0),
    cor (pw k e w) x = cor w (x - (k * e : Nat))
def tot_pw_sig : Prop :=
  ∀ (k e : Nat) (w : List Nat),
    tot (pw k e w) = k * e + tot w
def len_pw_sig : Prop :=
  ∀ (k e : Nat) (w : List Nat),
    (pw k e w).length = k + w.length
def split_sig : Prop :=
  ∀ (e : Nat) (w : List Nat) (h : ∀ a, a ∈ w → a % 2 = 0 → a = e),
    (∃ k, w = pw k e []) ∨ ∃ k o t, w = pw k e (o :: t) ∧ o % 2 = 1 ∧ o ∈ w ∧ ∀ a, a ∈ t → a ∈ w
def cor4_sig : Prop :=
  ∀ (w : List Nat) (pos : ∀ a, a ∈ w → 0 < a) (n3 : ∀ a, a ∈ w → a ≠ 3) (n12 : ¬ (1 ∈ w ∧ 2 ∈ w)),
    0 ≤ cor w 4
def clash_sig : Prop :=
  ∀ {p : Int} (hp : p = 0 ∨ p = 2) (e k o : Nat) (t v : List Nat) (he : e % 2 = 0) (ho : o % 2 = 1) (vis : (k * e + o + 1 : Int) % 4 = p ∨ 0 ≤ cor t 4) (hv : ∀ x : Int, x % 2 = 0 → x ≤ (k * e + o : Nat) + 1 → cor v x = 0) (hw : cor v ((k * e + o : Nat) + 3) = 0 ∨ cor v ((k * e + o : Nat) + 3) = -1) (h : Ph p (pw k e (o :: t)) v),
    False
def zero_before_sig : Prop :=
  ∀ (e k o : Nat) (t : List Nat) (he : e % 2 = 0) (x : Int) (hx : x % 2 = 0) (l : x ≤ (k * e + o : Nat)),
    cor (pw k e (o :: t)) x = 0
end RneFreeExpected.Neg

-- expected copy: module DownwardSparse
namespace RneFreeExpected.Neg
def cor_nil_sig : Prop :=
  ∀ (x : Int),
    cor [] x = 0
def ph_symm_sig : Prop :=
  ∀ {p : Int} {w v : List Nat} (h : Ph p w v),
    Ph p v w
def mul_mod4_sig : Prop :=
  ∀ (k e : Nat) (h : e % 4 = 0),
    (k * e) % 4 = 0
def mul_mod2_sig : Prop :=
  ∀ (k e : Nat) (h : e % 2 = 0),
    (k * e) % 2 = 0
def ph_pw_sig : Prop :=
  ∀ {p : Int} (k e : Nat) (he : e % 2 = 0) (hp : p = 0 ∨ p = 2) {w v : List Nat} (h : Ph p (pw k e w) (pw k e v)),
    ∃ q : Int, (q = 0 ∨ q = 2) ∧ Ph q w v
def after_sig : Prop :=
  ∀ {e k o : Nat} (t : List Nat) (he : e % 2 = 0) (ho : o % 2 = 1) (m : Nat) (hm : m % 2 = 1) (l : m < k * e + o),
    cor (pw k e (o :: t)) ((m : Nat) + 3) = 0 ∨ cor (pw k e (o :: t)) ((m : Nat) + 3) = -1
def Vis (A : Nat → Prop) (e : Nat) (p : Int) : Prop :=
  (p = 0 ∧ e % 4 = 0 ∧ ∀ a, A a → a % 2 = 1 → a % 4 = 3) ∨ (¬ A 3 ∧ ¬ (A 1 ∧ A 2))
def vis_use_sig : Prop :=
  ∀ {A : Nat → Prop} {e : Nat} {p : Int} (pos : ∀ a, A a → 0 < a) (V : Vis A e p) (k o : Nat) (t : List Nat) (ao : A o) (ho : o % 2 = 1) (it : ∀ a, a ∈ t → A a),
    (k * e + o + 1 : Int) % 4 = p ∨ 0 ≤ cor t 4
def decA_sig : Prop :=
  ∀ (A : Nat → Prop) (e : Nat) (e0 : 0 < e) (he : e % 2 = 0) (pos : ∀ a, A a → 0 < a) (one : ∀ a, A a → a % 2 = 0 → a = e) (inc : ∀ a b, A a → A b → a % 2 = 1 → b % 2 = 1 → a < b → (b - a) % e ≠ 0) (n : Nat),
    ∀ (p : Int) (w v : List Nat), (p = 0 ∨ p = 2) → Vis A e p → w.length ≤ n → In A w → In A v →
      tot w = tot v → Ph p w v → w = v
end RneFreeExpected.Neg

-- expected copy: module DownwardChain
namespace RneFreeExpected.Neg
def block_sig : Prop :=
  ∀ (u : Nat) (w : List Nat) (x : Int) (hu : u % 4 = 1) (hx : x % 4 = 0),
    cor (u :: 3 :: w) x = cor w (x - u - 3)
def cor4_ge_sig : Prop :=
  ∀ (u : Nat) (w : List Nat) (hu : u % 4 = 1) (h : ∀ a, a ∈ w → a = u ∨ a % 4 = 3),
    -1 ≤ cor w 4
def next3_sig : Prop :=
  ∀ (u : Nat) (w : List Nat) (hu : u % 4 = 1) (h : ∀ a, a ∈ w → a = u ∨ a % 4 = 3) (c : 1 + cor w 4 ≤ 0),
    ∃ t, w = 3 :: t
def chain_sig : Prop :=
  ∀ (A : Nat → Prop) (u b : Nat) (v : List Nat) (hu : u % 4 = 1) (hb : b % 4 = 3) (ab : A b) (cl : ∀ a, A a → a = u ∨ a % 4 = 3) (inc : ∀ a c, A a → A c → a % 4 = 3 → c % 4 = 3 → a < c → (c - a) % (u + 3) ≠ 0) (n : Nat),
    ∀ (k : Nat) (w : List Nat), w.length ≤ n → In A w → (k = 0 → w.head? ≠ some b) →
      (∀ x : Int, 0 ≤ x → x % 4 = 0 → cor w (x - (k * (u + 3) : Nat)) = cor (b :: v) x) → False
def decB_sig : Prop :=
  ∀ (A : Nat → Prop) (u : Nat) (hu : u % 4 = 1) (cl : ∀ a, A a → a = u ∨ a % 4 = 3) (inc : ∀ a c, A a → A c → a % 4 = 3 → c % 4 = 3 → a < c → (c - a) % (u + 3) ≠ 0) (w : List Nat),
    ∀ v, In A w → In A v → tot w = tot v → Ph 0 w v → w = v
end RneFreeExpected.Neg

-- expected copy: module DownwardConverse
namespace RneFreeExpected.Neg
def NSame (w v : List Nat) : Prop := ∀ x : Int, Legal x → nrun w x = nrun v x
def Good (x : Int) : Prop := x ≤ 0 ∨ x % 4 = 0
def nrun_app_sig : Prop :=
  ∀ (w v : List Nat) (x : Int),
    nrun (w ++ v) x = nrun v (nrun w x)
def good_odd_sig : Prop :=
  ∀ (o : Nat) (ho : o % 2 = 1) (x : Int) (h : Legal x),
    Good (R (x - o))
def legal_R_sig : Prop :=
  ∀ (x : Int),
    Legal (R x)
def legal_run_sig : Prop :=
  ∀ (w : List Nat) (x : Int) (h : Legal x),
    Legal (nrun w x)
def good_legal_sig : Prop :=
  ∀ {x : Int} (h : Good x),
    Legal x
def Eg (l r : List Nat) : Prop := ∀ x, Good x → nrun l x = nrun r x
def eg_of_cor_sig : Prop :=
  ∀ (l r : List Nat) (t : tot l = tot r) (h : ∀ x : Int, 0 < x → x % 4 = 0 → cor l x = cor r x),
    Eg l r
def zero_rep_sig : Prop :=
  ∀ (u k : Nat) (hu : u % 4 = 1) (w : List Nat) (x : Int) (hx : x % 4 = 0),
    cor (rep k [u, 3] ++ w) x = cor w (x - (k * (u + 3) : Nat))
def last_sig : Prop :=
  ∀ (a b s : Nat) (x : Int) (h : b = s + a),
    cor [a] (x - s) = cor [b] x
def tot_rep2_sig : Prop :=
  ∀ (k u : Nat),
    tot (rep k [u, 3]) = k * (u + 3)
def coll_core_sig : Prop :=
  ∀ {A : Nat → Prop} {l r : List Nat} (il : In A l) (ir : In A r) (len : l.length = r.length) (ne : l ≠ r) (o : Nat) (ao : A o) (ho : o % 2 = 1) (h : Eg l r),
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ NSame w v
def swap_sig : Prop :=
  ∀ {A : Nat → Prop} (l : List Nat) (a b o : Nat) (il : In A l) (aa : A a) (ab : A b) (ao : A o) (oo : o % 2 = 1) (ob : b % 2 = 1) (hd : ∃ c t, l = c :: t ∧ c ≠ b) (h : Eg (l ++ [a]) [b]),
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ NSame w v
def coll_of_npattern_sig : Prop :=
  ∀ {A : Nat → Prop} (pos : ∀ a, A a → 0 < a) (P : NPattern A),
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ NSame w v
end RneFreeExpected.Neg

-- expected copy: module DownwardMain
namespace RneFreeExpected.Neg
def NPattern.mono_sig : Prop :=
  ∀ {A B : Nat → Prop} (h : ∀ a, A a → B a) (P : NPattern A),
    NPattern B
def le_tot_sig : Prop :=
  ∀ {a : Nat} {L : List Nat} (h : a ∈ L),
    a ≤ tot L
def ph_of_same_sig : Prop :=
  ∀ {w v : List Nat} (h : NSame w v),
    tot w = tot v ∧ Ph 0 w v
def ninj_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP0 : ¬ NPattern A) (w v : List Nat) (iw : In A w) (iv : In A v) (T : tot w = tot v) (P : Ph 0 w v),
    w = v
def nfree_iff_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a),
    (∀ w v, In A w → In A v → NSame w v → w = v) ↔ ¬ NPattern A
def per_sig : Prop :=
  ∀ (w : List Nat) (x : Int) (h : (tot w : Int) + w.length < x),
    nrun w (x + 4) = nrun w x + 4
def window_ph_sig : Prop :=
  ∀ (N n : Nat) (w v : List Nat) (tw : tot w ≤ N) (tv : tot v ≤ N) (lw : w.length ≤ n) (lv : v.length ≤ n) (h : ∀ x : Int, 0 ≤ x → x ≤ N + n + 4 → x % 4 = 0 → nrun w x = nrun v x),
    tot w = tot v ∧ Ph 0 w v
def neg_message_sig : Prop :=
  ∀ (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ NPattern A) (N n : Nat) {M : Type} (enc : List Nat → M) (dec : M → Int → Int) (ok : ∀ w, In A w → tot w ≤ N → w.length = n → ∀ x : Int, 0 ≤ x → x ≤ N + n + 4 → x % 4 = 0 → dec (enc w) x = nrun w x) (w v : List Nat) (iw : In A w) (iv : In A v) (tw : tot w ≤ N) (tv : tot v ≤ N) (lw : w.length = n) (lv : v.length = n) (e : enc w = enc v),
    w = v
def neg_range_sig : Prop :=
  ∀ (w : List Nat) (x : Int),
    x - tot w ≤ nrun w x + w.length ∧ nrun w x ≤ x + w.length
def neg_quartet_sig : Prop :=
  NPattern (fun a => a = 3 ∨ a = 5 ∨ a = 7 ∨ a = 15)
def neg_quartet_sharp_sig : Prop :=
  ∀ (A : Nat → Prop) (sub : ∀ a, A a → a = 3 ∨ a = 5 ∨ a = 7 ∨ a = 15) (miss : ¬ (A 3 ∧ A 5 ∧ A 7 ∧ A 15)),
    ¬ NPattern A
end RneFreeExpected.Neg

-- expected copy: module Signed
namespace RneFreeExpected.Sg
def srun : List Int → Int → Int
  | [], x => x
  | t :: w, x => srun w (R (x + t))
def srun_app_sig : Prop :=
  ∀ (w v : List Int) (x : Int),
    srun (w ++ v) x = srun v (srun w x)
def R_mono_sig : Prop :=
  ∀ {x y : Int} (h : x ≤ y),
    R x ≤ R y
def srun_mono_sig : Prop :=
  ∀ (w : List Int) {x y : Int} (h : x ≤ y),
    srun w x ≤ srun w y
def find_sig : Prop :=
  ∀ (f : Nat → Nat) (c n : Nat),
    (∃ i, i < n ∧ f i = c) ∨ ∀ i, i < n → f i ≠ c
def pigeon_sig : Prop :=
  ∀ (M : Nat),
    ∀ f : Nat → Nat, (∀ i, i ≤ M → f i < M) → ∃ i j, i < j ∧ j ≤ M ∧ f i = f j
def code (B : Nat) (g : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n+1 => B * code B g n + g n
def code_lt_sig : Prop :=
  ∀ (B : Nat) (g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → g i < B),
    code B g n < B ^ n
def code_inj_sig : Prop :=
  ∀ (B : Nat) (g h : Nat → Nat) (n : Nat) (a : ∀ i, i < n → g i < B) (b : ∀ i, i < n → h i < B) (e : code B g n = code B h n),
    ∀ i, i < n → g i = h i
def tables_sig : Prop :=
  ∀ (g : Nat → Nat → Nat) (B N M : Nat) (hb : ∀ n i, i < N → g n i < B) (big : B ^ N < M),
    ∃ n m, n < m ∧ m < M ∧ ∀ i, i < N → g n i = g m i
def lin_exp_sig : Prop :=
  ∀ (c d : Nat),
    ∃ j, c * j + d < 2 ^ j
def poly_exp_sig : Prop :=
  ∀ (c d N : Nat),
    ∃ k, (c * k + d) ^ (N + 1) < 2 ^ k
def cnt (F : Nat → Int) (h : Int) : Nat → Nat
  | 0 => 0
  | n+1 => cnt F h n + if F n < h then 1 else 0
def cnt_le_sig : Prop :=
  ∀ (F : Nat → Int) (h : Int) (n : Nat),
    cnt F h n ≤ n
def cnt_ge_sig : Prop :=
  ∀ (F : Nat → Int) (h : Int) (i n : Nat) (l : i < n) (k : ∀ j, j ≤ i → F j < h),
    i + 1 ≤ cnt F h n
def cnt_stop_sig : Prop :=
  ∀ (F : Nat → Int) (h : Int) (i n : Nat) (k : ∀ j, i ≤ j → j < n → ¬ F j < h),
    cnt F h n ≤ i
def rows_sig : Prop :=
  ∀ (F G : Nat → Int) (S : Nat) (mf : ∀ i j, i ≤ j → F i ≤ F j) (mg : ∀ i j, i ≤ j → G i ≤ G j) (i : Nat) (l : i < S) (e : cnt F (G i) S = cnt G (G i) S),
    ¬ F i < G i
end RneFreeExpected.Sg

-- expected copy: module Mixed
namespace RneFreeExpected.Sg
def del (t : Int) : Int := if t % 4 = 1 then t - 1 else if t % 4 = 3 then t + 1 else t
def del_cases_sig : Prop :=
  ∀ (t : Int),
    (t % 4 = 1 ∧ del t = t - 1) ∨ (t % 4 = 3 ∧ del t = t + 1) ∨ (t % 2 = 0 ∧ del t = t)
def G (O : Prop) (y : Int) : Prop := y % 2 = 0 ∧ (O → y % 4 = 0)
def rp : Nat → Int → List Int
  | 0, _ => []
  | n+1, t => t :: t :: rp n t
def rp_run_sig : Prop :=
  ∀ (O : Prop) (t : Int) (c : Nat) (ht : t % 2 = 1 → O) (hc : t ≤ c ∧ -t ≤ c) (n : Nat) (y : Int) (g : G O y) (hy : (n * (2 * c + 2) : Nat) < y),
    srun (rp n t) y = y + n * (2 * del t) ∧ G O (y + n * (2 * del t)) ∧ y - (n * (2 * c + 2) : Nat) ≤ y + n * (2 * del t)
def rp_low_sig : Prop :=
  ∀ (t : Int) (c : Nat) (hc : t ≤ c) (n : Nat) (y : Int) (h : y + (n * (2 * c + 2) : Nat) ≤ 0),
    srun (rp n t) y = y + n * (2 * t)
def in_rp_sig : Prop :=
  ∀ {A : Int → Prop} {t : Int} (h : A t) (n : Nat),
    ∀ x, x ∈ rp n t → A x
def bU (a b : Nat) : List Int := (rp b a ++ rp b a) ++ (rp a (-(b:Int)) ++ rp a (-(b:Int)))
def bV (a b : Nat) : List Int := (rp b a ++ rp a (-(b:Int))) ++ (rp b a ++ rp a (-(b:Int)))
def uv_len_sig : Prop :=
  ∀ (a b : Nat),
    (bU a b).length = (bV a b).length
def uv_ne_sig : Prop :=
  ∀ (a b : Nat) (a0 : 0 < a) (b0 : 0 < b),
    bU a b ≠ bV a b
def wd (a b : Nat) : Nat → Nat → List Int
  | 0, _ => []
  | k+1, n => (if n % 2 = 0 then bU a b else bV a b) ++ wd a b k (n / 2)
def wd_len_sig : Prop :=
  ∀ (a b k : Nat),
    ∀ n m, (wd a b k n).length = (wd a b k m).length
def wd_inj_sig : Prop :=
  ∀ (a b : Nat) (a0 : 0 < a) (b0 : 0 < b) (k : Nat),
    ∀ n m, n < 2 ^ k → m < 2 ^ k →
    wd a b k n = wd a b k m → n = m
def wd_in_sig : Prop :=
  ∀ {A : Int → Prop} (a b : Nat) (ha : A a) (hb : A (-(b:Int))) (k n : Nat),
    ∀ x, x ∈ wd a b k n → A x
def Imp (p O : Prop) : Prop := p → O
def rm (a b : Nat) : Nat := 2 * (b * (2 * a + 2)) + 2 * (a * (2 * b + 2))
def dr (a b : Nat) : Int := 2 * (b * (2 * del a)) + 2 * (a * (2 * del (-(b:Int))))
def block_high_sig : Prop :=
  ∀ (a b : Nat) (O : Prop) (oa : Imp (a % 2 = 1) O) (ob : Imp (b % 2 = 1) O) (y : Int) (g : G O y) (h : (rm a b : Nat) < y),
    srun (bU a b) y = y + dr a b ∧ srun (bV a b) y = y + dr a b ∧ G O (y + dr a b)
def block_low_sig : Prop :=
  ∀ (a b : Nat) (y : Int) (h : y + (rm a b : Nat) ≤ 0),
    srun (bU a b) y = y ∧ srun (bV a b) y = y
def wd_low_sig : Prop :=
  ∀ (a b k : Nat),
    ∀ n (y : Int), y + (rm a b : Nat) ≤ 0 → srun (wd a b k n) y = y
def wd_high_sig : Prop :=
  ∀ (a b M : Nat) (O : Prop) (oa : Imp (a % 2 = 1) O) (ob : Imp (b % 2 = 1) O) (hM : -(M:Int) ≤ dr a b) (k : Nat),
    ∀ n (y : Int), G O y → (rm a b + k * M : Nat) < y → srun (wd a b k n) y = y + k * dr a b
def lead_sig : Prop :=
  ∀ (a b : Nat),
    ∃ c : Int, (c = a ∨ c = -(b:Int)) ∧
    ∀ x : Int, Legal x → (a + b : Nat) < x → G (a % 2 = 1 ∨ b % 2 = 1) (R (x + c)) ∧ x - (a + b : Nat) - 1 ≤ R (x + c)
def mixed_collision_sig : Prop :=
  ∀ (a b : Nat) (a0 : 0 < a) (b0 : 0 < b),
    ∃ w v : List Int,
    (∀ x, x ∈ w → x = a ∨ x = -(b:Int)) ∧ (∀ x, x ∈ v → x = a ∨ x = -(b:Int)) ∧
    w.length = v.length ∧ w ≠ v ∧ ∀ x : Int, Legal x → srun w x = srun v x
end RneFreeExpected.Sg

-- expected copy: module Complete
namespace RneFreeExpected
inductive Bad (A : Int → Prop) : Prop
  | zero : A 0 → Bad A
  | mixed (a b : Nat) : 0 < a → 0 < b → A a → A (-(b:Int)) → Bad A
  | pos : Pattern (fun n => 0 < n ∧ A (n:Int)) → Bad A
  | neg : Neg.NPattern (fun n => 0 < n ∧ A (-(n:Int))) → Bad A
def InZ (A : Int → Prop) (w : List Int) : Prop := ∀ a, a ∈ w → A a
def SameZ (w v : List Int) : Prop := ∀ x : Int, Legal x → Sg.srun w x = Sg.srun v x
def FreeZ (A : Int → Prop) : Prop := ∀ w v, InZ A w → InZ A v → SameZ w v → w = v
def FreeZeq (A : Int → Prop) : Prop :=
  ∀ w v, InZ A w → InZ A v → w.length = v.length → SameZ w v → w = v
def up (w : List Nat) : List Int := w.map fun n : Nat => (n : Int)
def dn (w : List Nat) : List Int := w.map fun n : Nat => -(n : Int)
def srun_up_sig : Prop :=
  ∀ (w : List Nat) (x : Int),
    Sg.srun (up w) x = run w x
def srun_dn_sig : Prop :=
  ∀ (w : List Nat) (x : Int),
    Sg.srun (dn w) x = Neg.nrun w x
def up_inj_sig : Prop :=
  ∀ {w v : List Nat} (h : up w = up v),
    w = v
def dn_inj_sig : Prop :=
  ∀ {w v : List Nat} (h : dn w = dn v),
    w = v
def all_up_sig : Prop :=
  ∀ (w : List Int) (h : ∀ a, a ∈ w → 0 < a),
    ∃ u, w = up u ∧ ∀ n, n ∈ u → 0 < n ∧ (n:Int) ∈ w
def all_dn_sig : Prop :=
  ∀ (w : List Int) (h : ∀ a, a ∈ w → a < 0),
    ∃ u, w = dn u ∧ ∀ n, n ∈ u → 0 < n ∧ -(n:Int) ∈ w
def scan_sig : Prop :=
  ∀ (p : Int → Prop) [DecidablePred p] (w : List Int),
    (∃ a, a ∈ w ∧ p a) ∨ ∀ a, a ∈ w → ¬ p a
def signs_sig : Prop :=
  ∀ (w : List Int),
    (∀ a, a ∈ w → 0 < a) ∨ (∀ a, a ∈ w → a < 0) ∨
    (∃ a, a ∈ w ∧ a = 0) ∨ ∃ a b, a ∈ w ∧ b ∈ w ∧ 0 < a ∧ b < 0
def free_of_good_sig : Prop :=
  ∀ (A : Int → Prop) (h : ¬ Bad A),
    FreeZ A
def collision_sig : Prop :=
  ∀ (A : Int → Prop) (B : Bad A) (z : ¬ A 0),
    ∃ w v, InZ A w ∧ InZ A v ∧ w.length = v.length ∧ w ≠ v ∧ SameZ w v
def zero_same_sig : Prop :=
  ∀ (x : Int) (h : Legal x),
    Sg.srun [0] x = Sg.srun [] x
def complete_sig : Prop :=
  ∀ (A : Int → Prop),
    FreeZ A ↔ ¬ Bad A
def complete_equal_length_sig : Prop :=
  ∀ (A : Int → Prop) (z : ¬ A 0),
    FreeZeq A ↔ ¬ Bad A
def serialZ (B : Int) : List Int → Int → Int
  | [], s => s
  | a :: w, s => serialZ B w (fl B (s + a))
def serialZ_eq_sig : Prop :=
  ∀ (B : Int) (hB : B % 4 = 0) (w : List Int) (x : Int),
    serialZ B w (B + x) = B + Sg.srun w x
def fp32_down_sig : Prop :=
  serialZ 16777216 [-1, -5] 16777220 = 16777215 ∧ serialZ 16777216 [-5, -1] 16777220 = 16777214
end RneFreeExpected

-- expected copy: module Fiber
namespace RneFreeExpected.Double
def ch : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _+1 => 0
  | s+1, k+1 => ch s k + ch s (k+1)
def Has.none_sig : Prop :=
  ∀ {P : W → Prop} (h : ∀ w, ¬ P w),
    Has P 0
def Has.single_sig : Prop :=
  ∀ {P : W → Prop} (h : ∀ w, P w ↔ w = []),
    Has P 1
def Sp (a : Nat) (p : Mode) (v : W) (k : Nat) (u : W) : Prop :=
  In (Pair a) u ∧ norm a p u = v ∧ u.length + k = v.length
def ch_zero_sig : Prop :=
  ∀ (s : Nat),
    ch s 0 = 1
def keep_sig : Prop :=
  ∀ {a : Nat} (p : Mode) (x : Nat) (v : W) (k : Nat) (hx : Pair a x) (nl : ¬ (x = 2 * a ∧ J a p)) (u : W),
    Sp a p (x :: v) k (x :: u) ↔ Sp a (adv p x) v k u
def fiber_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (n : Nat),
    ∀ (p : Mode) (v : W) (k : Nat), v.length ≤ n → Reduced a p v →
    Has (Sp a p v k) (ch (slots a p v) k)
def class_size_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (w : W) (iw : In (Pair a) w),
    Has (fun u => In (Pair a) u ∧ u.length = w.length ∧ Same u.reverse w.reverse)
      (ch (slots a .flat (norm a .flat w)) ((norm a .flat w).length - w.length))
def room_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (n : Nat),
    ∀ (p : Mode) (v : W), v.length ≤ n → Reduced a p v →
    (J a p → 3 * slots a p v ≤ v.length + 1) ∧ (¬ J a p → p ≠ .flat → 3 * slots a p v ≤ v.length) ∧
    (p = .flat → slots a p v = 0 ∨ 3 * slots a p v + 1 ≤ v.length)
def peak_bound_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (w : W) (iw : In (Pair a) w) (w0 : w ≠ []),
    ∃ s k, k ≤ s ∧ 1 + 3 * s ≤ w.length + k ∧
      Has (fun u => In (Pair a) u ∧ u.length = w.length ∧ Same u.reverse w.reverse) (ch s k)
def trip (a : Nat) : Nat → W → W
  | 0, t => t
  | s+1, t => 2*a :: a :: a :: trip a s t
def ones (a : Nat) : Nat → W
  | 0 => []
  | m+1 => a :: ones a m
def peak_sharp_sig : Prop :=
  ∀ {a : Nat} (odd : a % 2 = 1) (n s k : Nat) (ks : k ≤ s) (fit : 1 + 3 * s ≤ n + k),
    ∃ w, In (Pair a) w ∧ w.length = n ∧
      Has (fun u => In (Pair a) u ∧ u.length = n ∧ Same u.reverse w.reverse) (ch s k)
def peak32_sig : Prop :=
  ch 13 8 = 1287
end RneFreeExpected.Double

-- expected copy: module Bridge
namespace RneFreeExpected
open Sg
def zeros_unique_sig : Prop :=
  ∀ (A : Int → Prop) (only : ∀ a, A a → a = 0),
    FreeZeq A
def zero_swap_sig : Prop :=
  ∀ (a : Int),
    SameZ [0,a] [a,0]
def fixed_all_sig : Prop :=
  ∀ (A : Int → Prop),
    FreeZeq A ↔ (A 0 → ∀ a, A a → a = 0) ∧ (¬ A 0 → ¬ Bad A)
def budget : List Int → Nat
  | [] => 0
  | a::w => a.natAbs + 1 + budget w
def lowZ_sig : Prop :=
  ∀ (w : List Int) (x : Int) (h : x + budget w ≤ 0),
    srun w x = x + w.sum
def highZ_sig : Prop :=
  ∀ (w : List Int) (x : Int) (h : (budget w : Int) ≤ x),
    srun w (x+4) = srun w x + 4
def windowZ_sig : Prop :=
  ∀ (B : Int) (b : B%4=0) (N : Nat) (w v : List Int) (u : budget w ≤ N) (t : budget v ≤ N),
    SameZ w v ↔ ∀ x : Int, -(N:Int) ≤ x → x ≤ N+3 → Legal x →
      serialZ B w (B+x) = serialZ B v (B+x)
def SafeZ (B : Int) : List Int → Int → Prop
  | [], s => B ≤ 2*s ∧ s < 2*B
  | a::w,s => B ≤ 2*s ∧ s < 2*B ∧ B ≤ 2*(s+a) ∧ s+a < 2*B ∧ SafeZ B w (fl B (s+a))
def safeZ_sig : Prop :=
  ∀ (B : Int) (w : List Int) (s : Int) (lo : B ≤ 2*(s-budget w)) (hi : s+budget w < 2*B),
    SafeZ B w s
def rangeZ_sig : Prop :=
  ∀ (B : Int) (N : Nat) (lo : 4*(N:Int) ≤ B) (hi : 2*(N:Int)+3 < B) (w : List Int) (u : budget w ≤ N) (x : Int) (a : -(N:Int) ≤ x) (c : x ≤ N+3),
    SafeZ B w (B+x)
def shortN7_sig : Prop :=
  SameZ [-3,-5,-3,-7] [-3,-15]
end RneFreeExpected
namespace RneFreeExpected
def down_slot_sig : Prop :=
  ∀ (x : Int) (h : x ≤ 0 ∨ x%4=0),
    Sg.srun [-2,-2] x = Sg.srun [-1,-2,-1] x
def phase_trap_sig : Prop :=
  (∀ x : Int, x%4=0 → Sg.srun [-2,-2,-1,-2,-1] x = Sg.srun [-1,-2,-1,-2,-2] x) ∧
    serialZ 16777216 [-2,-2,-1,-2,-1] 16777218 = 16777210 ∧
    serialZ 16777216 [-1,-2,-1,-2,-2] 16777218 = 16777209
end RneFreeExpected
namespace RneFreeExpected
def pattern_some_sig : Prop :=
  ∀ {A : Nat → Prop} (P : Pattern A),
    ∃ a, A a
def npattern_some_sig : Prop :=
  ∀ {A : Nat → Prop} (P : Neg.NPattern A),
    ∃ a, A a
def up_quartet_sig : Prop :=
  ∀ (A : Int → Prop) (sub : ∀ a, A a → a = 5 ∨ a = 6 ∨ a = 7 ∨ a = 18),
    FreeZ A ↔ ¬ (A 5 ∧ A 6 ∧ A 7 ∧ A 18)
def down_quartet_sig : Prop :=
  ∀ (A : Int → Prop) (sub : ∀ a, A a → a = -3 ∨ a = -5 ∨ a = -7 ∨ a = -15),
    FreeZ A ↔ ¬ (A (-3) ∧ A (-5) ∧ A (-7) ∧ A (-15))
end RneFreeExpected

/-! ## The audit -/

open Lean Meta Elab Command

namespace RneFreeAudit

/-- Ordered list of authored theorems. -/
def theorems : String := "
RneFree.m4
RneFree.tot_app
RneFree.tot_rev
RneFree.ex_app
RneFree.rst_cons_lt
RneFree.rst_cons_ge
RneFree.rst_lt
RneFree.rst_le
RneFree.rst_ge
RneFree.dig_cases
RneFree.R_cases
RneFree.R_even
RneFree.R_nonpos
RneFree.transition
RneFree.upper
RneFree.dig_eq
RneFree.run_low
RneFree.digits
RneFree.sig_of_same
RneFree.same_of_sig
RneFree.in_nil
RneFree.in_cons
RneFree.in_app
RneFree.fol_dig
RneFree.fol_app
RneFree.rep_facts
RneFree.in_rep
RneFree.coll_mk
RneFree.adv0
RneFree.adv1
RneFree.adv3
RneFree.adv2f
RneFree.adv2u
RneFree.adv2d
RneFree.cmp
RneFree.exists_pre
RneFree.mod_split
RneFree.in1
RneFree.in2
RneFree.coll2
RneFree.pair_facts
RneFree.km4
RneFree.coll7
RneFree.coll6d
RneFree.coll6u
RneFree.swap
RneFree.coll_of_pattern
RneFree.pv_fun
RneFree.adv_cases
RneFree.snoc_vals
RneFree.pv_ne
RneFree.orb_per
RneFree.adv_per
RneFree.split3
RneFree.cut_at
RneFree.loc3
RneFree.ex_class1
RneFree.ex_class2
RneFree.rel1
RneFree.pv1
RneFree.loc1
RneFree.pv2
RneFree.loc2
RneFree.sync
RneFree.sil_iff
RneFree.orb_shift
RneFree.orb0_inj
RneFree.rst_zero
RneFree.walk
RneFree.decode
RneFree.dig0
RneFree.deq_tail
RneFree.two
RneFree.clash1
RneFree.run2
RneFree.clash2
RneFree.path1
RneFree.decode1
RneFree.path2u
RneFree.path2d
RneFree.adv_eq_up
RneFree.adv_eq_down
RneFree.decode2
RneFree.Pattern.mono
RneFree.sig_inj
RneFree.window_recovers
RneFree.R_legal
RneFree.run_legal
RneFree.run_app
RneFree.app_split
RneFree.same_tot
RneFree.equal_length_collision
RneFree.free_iff_no_pattern
RneFree.free_iff_equal_length
RneFree.message_injective
RneFree.fl_spec
RneFree.serial_eq_run
RneFree.fp32_witness
RneFree.four_letter_obstruction
RneFree.Double.phase
RneFree.Double.reduced
RneFree.Double.preserves
RneFree.Double.sample
RneFree.Double.distinct
RneFree.Double.unique
RneFree.Double.same_iff
RneFree.Double.extend
RneFree.Double.bounds
RneFree.Double.disjoint
RneFree.Double.spell
RneFree.Double.image_iff
RneFree.Double.Has.pre
RneFree.Double.Has.cast
RneFree.Double.Has.join
RneFree.Double.Has.two
RneFree.Double.step
RneFree.Double.branch
RneFree.Double.exactBranch
RneFree.Double.pending
RneFree.Double.locked
RneFree.Double.fork
RneFree.Double.one
RneFree.Double.initI
RneFree.Double.six
RneFree.Double.count
RneFree.Double.examples
RneFree.Double.recurrence
RneFree.Double.initial
RneFree.Double.labels
RneFree.safe
RneFree.safe_window
RneFree.window_iff
RneFree.fixed_injective
RneFree.proper_free
RneFree.four_collision
RneFree.Neg.nrun_low
RneFree.Neg.cor_low
RneFree.Neg.cor_cons
RneFree.Neg.cor_le
RneFree.Neg.R_e
RneFree.Neg.R_1
RneFree.Neg.R_3
RneFree.Neg.cor_even
RneFree.Neg.cor_dn
RneFree.Neg.cor_up
RneFree.Neg.cor_one
RneFree.Neg.cor_three
RneFree.Neg.ph_tail
RneFree.Neg.cor_pw
RneFree.Neg.tot_pw
RneFree.Neg.len_pw
RneFree.Neg.split
RneFree.Neg.cor4
RneFree.Neg.clash
RneFree.Neg.zero_before
RneFree.Neg.cor_nil
RneFree.Neg.ph_symm
RneFree.Neg.mul_mod4
RneFree.Neg.mul_mod2
RneFree.Neg.ph_pw
RneFree.Neg.after
RneFree.Neg.vis_use
RneFree.Neg.decA
RneFree.Neg.block
RneFree.Neg.cor4_ge
RneFree.Neg.next3
RneFree.Neg.chain
RneFree.Neg.decB
RneFree.Neg.nrun_app
RneFree.Neg.good_odd
RneFree.Neg.legal_R
RneFree.Neg.legal_run
RneFree.Neg.good_legal
RneFree.Neg.eg_of_cor
RneFree.Neg.zero_rep
RneFree.Neg.last
RneFree.Neg.tot_rep2
RneFree.Neg.coll_core
RneFree.Neg.swap
RneFree.Neg.coll_of_npattern
RneFree.Neg.NPattern.mono
RneFree.Neg.le_tot
RneFree.Neg.ph_of_same
RneFree.Neg.ninj
RneFree.Neg.nfree_iff
RneFree.Neg.per
RneFree.Neg.window_ph
RneFree.Neg.neg_message
RneFree.Neg.neg_range
RneFree.Neg.neg_quartet
RneFree.Neg.neg_quartet_sharp
RneFree.Sg.srun_app
RneFree.Sg.R_mono
RneFree.Sg.srun_mono
RneFree.Sg.find
RneFree.Sg.pigeon
RneFree.Sg.code_lt
RneFree.Sg.code_inj
RneFree.Sg.tables
RneFree.Sg.lin_exp
RneFree.Sg.poly_exp
RneFree.Sg.cnt_le
RneFree.Sg.cnt_ge
RneFree.Sg.cnt_stop
RneFree.Sg.rows
RneFree.Sg.del_cases
RneFree.Sg.rp_run
RneFree.Sg.rp_low
RneFree.Sg.in_rp
RneFree.Sg.uv_len
RneFree.Sg.uv_ne
RneFree.Sg.wd_len
RneFree.Sg.wd_inj
RneFree.Sg.wd_in
RneFree.Sg.block_high
RneFree.Sg.block_low
RneFree.Sg.wd_low
RneFree.Sg.wd_high
RneFree.Sg.lead
RneFree.Sg.mixed_collision
RneFree.srun_up
RneFree.srun_dn
RneFree.up_inj
RneFree.dn_inj
RneFree.all_up
RneFree.all_dn
RneFree.scan
RneFree.signs
RneFree.free_of_good
RneFree.collision
RneFree.zero_same
RneFree.complete
RneFree.complete_equal_length
RneFree.serialZ_eq
RneFree.fp32_down
RneFree.Double.Has.none
RneFree.Double.Has.single
RneFree.Double.ch_zero
RneFree.Double.keep
RneFree.Double.fiber
RneFree.Double.class_size
RneFree.Double.room
RneFree.Double.peak_bound
RneFree.Double.peak_sharp
RneFree.Double.peak32
RneFree.zeros_unique
RneFree.zero_swap
RneFree.fixed_all
RneFree.lowZ
RneFree.highZ
RneFree.windowZ
RneFree.safeZ
RneFree.rangeZ
RneFree.shortN7
RneFree.down_slot
RneFree.phase_trap
RneFree.pattern_some
RneFree.npattern_some
RneFree.up_quartet
RneFree.down_quartet
"

/-- Theorems that carry the claims of the study. -/
def headlines : Array Name := #[
  `RneFree.complete, `RneFree.complete_equal_length, `RneFree.fixed_all, `RneFree.free_iff_no_pattern,
  `RneFree.free_iff_equal_length, `RneFree.equal_length_collision, `RneFree.window_recovers, `RneFree.window_iff,
  `RneFree.safe_window, `RneFree.fixed_injective, `RneFree.message_injective, `RneFree.windowZ, `RneFree.rangeZ,
  `RneFree.safeZ, `RneFree.Neg.nfree_iff, `RneFree.Neg.coll_of_npattern, `RneFree.Neg.window_ph,
  `RneFree.Neg.neg_message, `RneFree.Neg.neg_quartet_sharp, `RneFree.Sg.mixed_collision, `RneFree.up_quartet,
  `RneFree.down_quartet, `RneFree.proper_free, `RneFree.four_collision, `RneFree.shortN7, `RneFree.Double.labels,
  `RneFree.Double.recurrence, `RneFree.Double.initial, `RneFree.Double.examples, `RneFree.Double.class_size,
  `RneFree.Double.peak_bound, `RneFree.Double.peak_sharp, `RneFree.Double.peak32, `RneFree.serial_eq_run,
  `RneFree.serialZ_eq, `RneFree.fl_spec, `RneFree.fp32_witness, `RneFree.fp32_down, `RneFree.down_slot,
  `RneFree.phase_trap]

/-- Headlines that need fewer than two axioms, with the number they use. -/
def axiomFreeOk : Array (Name × Nat) := #[
  (`RneFree.Double.initial, 0), (`RneFree.Double.examples, 0), (`RneFree.Double.peak32, 0),
  (`RneFree.fp32_witness, 0), (`RneFree.fp32_down, 0)]

/-- Structure projections that Lean records as theorems. There are none. -/
def projections : Array Name := #[]

/-- Run-time replacements that Lean itself generates. -/
def replaced : Array (Name × Name) := #[(`RneFree.Mode.ctorIdx, `RneFree.Mode.ctorIdx._impl)]

/-- Registered instances: name, priority, order of argument synthesis. -/
def registered : Array (Name × Nat × Array Nat) := #[
  (`RneFree.Mode._sizeOf_inst, 1000, #[]), (`RneFree.instDecidableEqMode, 1000, #[]),
  (`RneFree.Double.decJ, 1000, #[]), (`RneFree.Double.Six._sizeOf_inst, 1000, #[])]

/-- One line per library module: entries added to each environment extension. -/
def metadata : String := "
RneFreeAlphabet.Transfer Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:20 Lean.Compiler.LCNF.baseExt:16 Lean.Compiler.LCNF.impureSigExt:43 Lean.Compiler.LCNF.monoExt:24 Lean.Compiler.LCNF.monoTypeExt:4 Lean.Compiler.implementedByAttr:1 Lean.Compiler.inlineAttrs:6 Lean.Elab.Structural.eqnInfoExt:4 Lean.Elab.Term.elabAsElim:3 Lean.IR.declMapExt:43 Lean.Meta.Grind.grindExt:3 Lean.Meta.Match.Extension.extension:5 Lean.Meta.completionBlackListExt:7 Lean.Meta.instanceExtension:2 Lean.Meta.simpExtension:3 Lean.auxRecExt:6 Lean.backwardDefeqAttr:17 Lean.deprecatedModuleExt:1 Lean.noConfusionExt:1 Lean.protectedExt:8 _private.Lean.AuxRecursor.0.Lean.sparseCasesOnExt:3 _private.Lean.Compiler.LCNF.MonoTypes.0.Lean.Compiler.LCNF.trivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.ctorLayoutExt:3 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTrivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTypeExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:10 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:193 recExt:4 reducibilityCore:20
RneFreeAlphabet.Patterns Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:1 Lean.Compiler.LCNF.baseExt:1 Lean.Compiler.LCNF.impureSigExt:2 Lean.Compiler.LCNF.monoExt:1 Lean.Compiler.LCNF.monoTypeExt:11 Lean.Compiler.inlineAttrs:2 Lean.Elab.Structural.eqnInfoExt:2 Lean.IR.declMapExt:2 Lean.Meta.Match.Extension.extension:2 Lean.auxRecExt:2 Lean.backwardDefeqAttr:4 Lean.deprecatedModuleExt:1 Lean.protectedExt:1 _private.Lean.Compiler.LCNF.MonoTypes.0.Lean.Compiler.LCNF.trivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTrivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTypeExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:4 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:151 recExt:2 reducibilityCore:6
RneFreeAlphabet.LocalState Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:1 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:12
RneFreeAlphabet.LocalLarge Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:1 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:116
RneFreeAlphabet.LocalSmall Lean.Compiler.inlineAttrs:1 Lean.Meta.Match.Extension.extension:1 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:1 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:268 reducibilityCore:1
RneFreeAlphabet.Decode Lean.Compiler.inlineAttrs:1 Lean.Elab.Structural.eqnInfoExt:1 Lean.Meta.Match.Extension.extension:1 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:2 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:59 recExt:1 reducibilityCore:2
RneFreeAlphabet.SmallLetters Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:1 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:64
RneFreeAlphabet.ResidueClasses Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:1 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:88
RneFreeAlphabet.Upward Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:2 Lean.Compiler.LCNF.baseExt:2 Lean.Compiler.LCNF.impureSigExt:7 Lean.Compiler.LCNF.monoExt:5 Lean.Compiler.inlineAttrs:1 Lean.Elab.Structural.eqnInfoExt:1 Lean.IR.declMapExt:7 Lean.Meta.Match.Extension.extension:1 Lean.backwardDefeqAttr:2 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:3 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:71 recExt:1 reducibilityCore:2
RneFreeAlphabet.OddDouble Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:2 Lean.Compiler.LCNF.baseExt:2 Lean.Compiler.LCNF.impureSigExt:4 Lean.Compiler.LCNF.monoExt:2 Lean.Compiler.inlineAttrs:1 Lean.Elab.Structural.eqnInfoExt:2 Lean.IR.declMapExt:4 Lean.Meta.Match.Extension.extension:1 Lean.Meta.instanceExtension:1 Lean.backwardDefeqAttr:6 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:3 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:61 recExt:2 reducibilityCore:4
RneFreeAlphabet.Lengths Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:2 Lean.Compiler.LCNF.baseExt:2 Lean.Compiler.LCNF.impureSigExt:4 Lean.Compiler.LCNF.monoExt:2 Lean.Compiler.inlineAttrs:1 Lean.Elab.Structural.eqnInfoExt:1 Lean.IR.declMapExt:4 Lean.Meta.Match.Extension.extension:1 Lean.backwardDefeqAttr:3 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:3 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:29 recExt:1 reducibilityCore:2
RneFreeAlphabet.Count Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:1 Lean.Compiler.LCNF.baseExt:1 Lean.Compiler.LCNF.impureSigExt:3 Lean.Compiler.LCNF.monoExt:2 Lean.Compiler.LCNF.monoTypeExt:2 Lean.Compiler.inlineAttrs:5 Lean.Elab.Structural.eqnInfoExt:1 Lean.IR.declMapExt:3 Lean.Meta.Grind.grindExt:1 Lean.Meta.Match.Extension.extension:3 Lean.Meta.completionBlackListExt:2 Lean.Meta.instanceExtension:1 Lean.Meta.simpExtension:2 Lean.auxRecExt:2 Lean.backwardDefeqAttr:1 Lean.deprecatedModuleExt:1 Lean.noConfusionExt:2 Lean.projectionFnInfoExt:6 Lean.protectedExt:4 _private.Lean.Compiler.LCNF.MonoTypes.0.Lean.Compiler.LCNF.trivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.ctorLayoutExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTrivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTypeExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:6 _private.Lean.Structure.0.Lean.structureExt:1 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:76 recExt:1 reducibilityCore:17
RneFreeAlphabet.Series Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:2 Lean.Compiler.LCNF.baseExt:2 Lean.Compiler.LCNF.impureSigExt:3 Lean.Compiler.LCNF.monoExt:2 Lean.IR.declMapExt:3 Lean.backwardDefeqAttr:3 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:2 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:11
RneFreeAlphabet.Window Lean.Compiler.inlineAttrs:1 Lean.Elab.Structural.eqnInfoExt:1 Lean.Meta.Match.Extension.extension:1 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:2 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:38 recExt:1 reducibilityCore:2
RneFreeAlphabet.Downward Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:3 Lean.Compiler.LCNF.baseExt:3 Lean.Compiler.LCNF.impureSigExt:4 Lean.Compiler.LCNF.monoExt:3 Lean.Compiler.LCNF.monoTypeExt:8 Lean.Compiler.inlineAttrs:2 Lean.Elab.Structural.eqnInfoExt:2 Lean.IR.declMapExt:4 Lean.Meta.Match.Extension.extension:2 Lean.auxRecExt:2 Lean.backwardDefeqAttr:4 Lean.deprecatedModuleExt:1 Lean.protectedExt:1 _private.Lean.Compiler.LCNF.MonoTypes.0.Lean.Compiler.LCNF.trivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTrivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTypeExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:5 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:107 recExt:2 reducibilityCore:6
RneFreeAlphabet.DownwardSparse Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:2 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:33
RneFreeAlphabet.DownwardChain Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:2 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:56
RneFreeAlphabet.DownwardConverse Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:2 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:91
RneFreeAlphabet.DownwardMain Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:3 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:55
RneFreeAlphabet.Signed Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:3 Lean.Compiler.LCNF.baseExt:3 Lean.Compiler.LCNF.impureSigExt:6 Lean.Compiler.LCNF.monoExt:3 Lean.Compiler.inlineAttrs:2 Lean.Elab.Structural.eqnInfoExt:3 Lean.IR.declMapExt:6 Lean.Meta.Match.Extension.extension:2 Lean.backwardDefeqAttr:4 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:4 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:74 recExt:3 reducibilityCore:5
RneFreeAlphabet.Mixed Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:7 Lean.Compiler.LCNF.baseExt:7 Lean.Compiler.LCNF.impureSigExt:15 Lean.Compiler.LCNF.monoExt:11 Lean.Compiler.inlineAttrs:3 Lean.Elab.Structural.eqnInfoExt:2 Lean.IR.declMapExt:15 Lean.Meta.Match.Extension.extension:3 Lean.backwardDefeqAttr:6 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:4 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:145 recExt:2 reducibilityCore:5
RneFreeAlphabet.Complete Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:7 Lean.Compiler.LCNF.baseExt:7 Lean.Compiler.LCNF.impureSigExt:8 Lean.Compiler.LCNF.monoExt:7 Lean.Compiler.LCNF.monoTypeExt:5 Lean.Compiler.inlineAttrs:1 Lean.Elab.Structural.eqnInfoExt:1 Lean.IR.declMapExt:8 Lean.Meta.Match.Extension.extension:1 Lean.auxRecExt:2 Lean.backwardDefeqAttr:4 Lean.deprecatedModuleExt:1 Lean.protectedExt:1 _private.Lean.Compiler.LCNF.MonoTypes.0.Lean.Compiler.LCNF.trivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.Specialize.0.Lean.Compiler.LCNF.Specialize.specCacheExt:4 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTrivialStructureInfoExt:1 _private.Lean.Compiler.LCNF.ToImpureType.0.Lean.Compiler.LCNF.impureTypeExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:3 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:52 recExt:1 reducibilityCore:4
RneFreeAlphabet.Fiber Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:5 Lean.Compiler.LCNF.baseExt:4 Lean.Compiler.LCNF.impureSigExt:10 Lean.Compiler.LCNF.monoExt:5 Lean.Compiler.inlineAttrs:4 Lean.Elab.Structural.eqnInfoExt:3 Lean.IR.declMapExt:10 Lean.Meta.Match.Extension.extension:3 Lean.backwardDefeqAttr:6 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:6 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:89 recExt:3 reducibilityCore:6
RneFreeAlphabet.Bridge Lean.Compiler.LCNF.UnreachableBranches.functionSummariesExt:1 Lean.Compiler.LCNF.baseExt:1 Lean.Compiler.LCNF.impureSigExt:2 Lean.Compiler.LCNF.monoExt:1 Lean.Compiler.inlineAttrs:2 Lean.Elab.Structural.eqnInfoExt:2 Lean.IR.declMapExt:2 Lean.Meta.Match.Extension.extension:2 Lean.backwardDefeqAttr:4 Lean.deprecatedModuleExt:1 _private.Lean.Namespace.0.Lean.namespacesExt:3 _private.Lean.Util.CollectAxioms.0.Lean.exportedAxiomsExt:79 recExt:2 reducibilityCore:4
RneFreeAlphabet Lean.deprecatedModuleExt:1
"

/-- One line per library constant. -/
def inventory : String := "
RneFreeAlphabet.Bridge|RneFree.SafeZ._f|def:abbrev:safe|reducible|[]|none|e1e7601e55af57a074e18fd158e929c2
RneFreeAlphabet.Bridge|RneFree.SafeZ._sunfold|def:regular15:safe|semireducible|[]|none|7c36dea006876bd5630761aa3c49e820
RneFreeAlphabet.Bridge|RneFree.SafeZ._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|380924a5a63894c34a96b645b0214329
RneFreeAlphabet.Bridge|RneFree.SafeZ.eq_1|theorem|semireducible|[]|none|34e36589dad7e9c7081fafb36989b9da
RneFreeAlphabet.Bridge|RneFree.SafeZ.eq_2|theorem|semireducible|[]|none|6d91137ea3d8319c9069d829410d4271
RneFreeAlphabet.Bridge|RneFree.SafeZ.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|11a284945feda9a95b1c210ad01449bf
RneFreeAlphabet.Bridge|RneFree.SafeZ|def:regular14:safe|semireducible|[]|none|a4115009faddadb550035aa13f44d5ad
RneFreeAlphabet.Bridge|RneFree.budget._f|def:abbrev:safe|reducible|[]|none|a157b4dfddfd5937b9d8c89f6150279e
RneFreeAlphabet.Bridge|RneFree.budget._sunfold|def:regular4:safe|semireducible|[]|none|40dfb7d317aa0c68cc2c8a72c6206d8e
RneFreeAlphabet.Bridge|RneFree.budget._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|34ceeb44ad33c7b72fc80b827695c652
RneFreeAlphabet.Bridge|RneFree.budget.eq_1|theorem|semireducible|[]|none|fad639e5c438e9847b337d94cf59691e
RneFreeAlphabet.Bridge|RneFree.budget.eq_2|theorem|semireducible|[]|none|73196589ed8bf1f8e5f44868bc4ccf2b
RneFreeAlphabet.Bridge|RneFree.budget.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|40b1482306c5937b545445e78f882365
RneFreeAlphabet.Bridge|RneFree.budget|def:regular3:safe|semireducible|[]|none|9482d402d18f8d5155344b3ca05e4ffb
RneFreeAlphabet.Bridge|RneFree.down_quartet._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|18edf7031ff26d6a068653f9015d267b
RneFreeAlphabet.Bridge|RneFree.down_quartet._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|113908991e96397658acdadd44177135
RneFreeAlphabet.Bridge|RneFree.down_quartet._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|91641b79ca7b538a9604ec2ce561f9b0
RneFreeAlphabet.Bridge|RneFree.down_quartet._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|1da74e7e84c457c35ac4e3cc820eb2b7
RneFreeAlphabet.Bridge|RneFree.down_quartet|theorem|semireducible|[]|propext+Quot.sound|99722c5bd5e66ef67f244837a8b456fc
RneFreeAlphabet.Bridge|RneFree.down_slot._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|82f8955fe6218631fca5e6197446e6fe
RneFreeAlphabet.Bridge|RneFree.down_slot|theorem|semireducible|[]|propext+Quot.sound|b3763016eab2077715cabd4b2017ee07
RneFreeAlphabet.Bridge|RneFree.fixed_all._simp_1_1|theorem|semireducible|[u_1]|propext|10287398b532096f30746e1f3702620d
RneFreeAlphabet.Bridge|RneFree.fixed_all._simp_1_2|theorem|semireducible|[u_1]|propext|719f1747625c9168ab3549e1450b9a60
RneFreeAlphabet.Bridge|RneFree.fixed_all|theorem|semireducible|[]|propext+Quot.sound|cd77c4855f871820d493536f47c9c3f2
RneFreeAlphabet.Bridge|RneFree.highZ._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|364ea8c54606e6f29648b7cce9cfa709
RneFreeAlphabet.Bridge|RneFree.highZ._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|a0f6e2e254fabd37cbeceb16e8f42b0e
RneFreeAlphabet.Bridge|RneFree.highZ|theorem|semireducible|[]|propext+Quot.sound|74d6d5387a67b095bd094382c6a3984c
RneFreeAlphabet.Bridge|RneFree.lowZ._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|4259c0132ae765e8e7a8b846b8baa04f
RneFreeAlphabet.Bridge|RneFree.lowZ._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|14ed2bf025f1ed1f6d6ef68cff0035ca
RneFreeAlphabet.Bridge|RneFree.lowZ|theorem|semireducible|[]|propext+Quot.sound|7381be73e7c4b4a1a526a68acebade9d
RneFreeAlphabet.Bridge|RneFree.npattern_some|theorem|semireducible|[]|none|0f7552ff5ba9f65c14c1042b681e61e4
RneFreeAlphabet.Bridge|RneFree.pattern_some|theorem|semireducible|[]|none|0fd072637ade1c8ce8e4e400ad97507f
RneFreeAlphabet.Bridge|RneFree.phase_trap._proof_1_1|theorem|semireducible|[]|none|62b92c1ef6e07246cabc3cdee4dc6a1f
RneFreeAlphabet.Bridge|RneFree.phase_trap._proof_1_2|theorem|semireducible|[]|none|61fdad43a32e6fd3e65cf84878452a62
RneFreeAlphabet.Bridge|RneFree.phase_trap._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|f72702f84bd5597049b5a5e95f0df12b
RneFreeAlphabet.Bridge|RneFree.phase_trap|theorem|semireducible|[]|propext+Quot.sound|6f8b87d9a7804c61582cfa114eef1e62
RneFreeAlphabet.Bridge|RneFree.rangeZ._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|68e54a698b570944c14aa20257be2711
RneFreeAlphabet.Bridge|RneFree.rangeZ._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|c7ce5583952577f666e171ad415e3875
RneFreeAlphabet.Bridge|RneFree.rangeZ|theorem|semireducible|[]|propext+Quot.sound|07fd0cc72616751c2b193fb962cc5d5e
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|f14038a06897f27294e04975314f3bc7
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|8bdc5a22c0cdb916b3f27dea6c93bd89
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|f9ac02a3b77650611671e0607fb7a6f2
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|c3787348c62558619ce4a47c43b6b37b
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|22d1a940cbdc1f92dda57256a6147f41
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|3b6a560bd38ae168f5f21ec2255b8cb1
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|3cd40237d402be2a39a8eb0790024103
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|0e489131a2a1f0fa7b00f8a3f7cb9e1f
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|c516dfea009a5ef454d56ef0eef64a3b
RneFreeAlphabet.Bridge|RneFree.safeZ._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|1fa37317f2beebf9a7e04b1c7957a4c3
RneFreeAlphabet.Bridge|RneFree.safeZ|theorem|semireducible|[]|propext+Quot.sound|9f99269fe92a9de56549e203b33077b0
RneFreeAlphabet.Bridge|RneFree.shortN7._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|5e37d6131dad803277c21cf10f091da8
RneFreeAlphabet.Bridge|RneFree.shortN7|theorem|semireducible|[]|propext+Quot.sound|c55cb7147cc1f7415d8db4de50319ed3
RneFreeAlphabet.Bridge|RneFree.up_quartet._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|3f44a4cecd8392e438ad4bdb57e5eed0
RneFreeAlphabet.Bridge|RneFree.up_quartet._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|95661121cc6d3329194008d903795c0b
RneFreeAlphabet.Bridge|RneFree.up_quartet._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|4f1595afce82c334a93891c25c0d8b6b
RneFreeAlphabet.Bridge|RneFree.up_quartet._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|11f97b0765d4d7e28d50544b32093db0
RneFreeAlphabet.Bridge|RneFree.up_quartet|theorem|semireducible|[]|propext+Quot.sound|ada114589a1fce8fda2331fc94b0bff6
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|3d2706c303ecf3ca1a1c0ef413f1e49d
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|a265e84711e95ff635efdedbed904ddb
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|25639b8648e534a5b6e5bdf92e3864d0
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|9d06324babf0ba058dbf4acd721a46cc
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|2acf690f82dd1fb2f281d54d09e47d03
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|aaae5c585be890ed2fc378da915faf0f
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|3fe1e3d2353a48957444f40aa61e801f
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|a2620798644781e9626784beb365e376
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|f7878b2df674938bffe8280c9658826d
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|9118f8fb82e46be6737d894b2c313ea6
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|95af8736fcceb14795a6b0a177c161fa
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|3dcefbf1629b006d33ae0b308bc28215
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|987eed889bf5f47249d7d905bdcc9038
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|cbbdb7e011c443d6ce83c8c997e4c938
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|0de253752942110eaeb8ff501789a889
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|9732e8182404f16eef1b02c4ecb8ab49
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|1baf06a9692cfb0265f92f3acbd80fe1
RneFreeAlphabet.Bridge|RneFree.windowZ._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|7f9aef58c06b7c13d995f4cdec2a0e91
RneFreeAlphabet.Bridge|RneFree.windowZ|theorem|semireducible|[]|propext+Quot.sound|57dcf62e5512a629d1f9c0f100078d67
RneFreeAlphabet.Bridge|RneFree.zero_swap._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8f300d24660898206df0f17114e84981
RneFreeAlphabet.Bridge|RneFree.zero_swap|theorem|semireducible|[]|propext+Quot.sound|9d6acbd2e0f430e643923b829b85fc9d
RneFreeAlphabet.Bridge|RneFree.zeros_unique|theorem|semireducible|[]|none|07bc66535edbf27cf14dd636d850e3c4
RneFreeAlphabet.Complete|RneFree.Bad.casesOn|def:abbrev:safe|reducible|[]|none|7b090c6db9cdfa27567715fe332b21da
RneFreeAlphabet.Complete|RneFree.Bad.mixed|constructor:RneFree.Bad:1:1:6:false|semireducible|[]|none|104718a6b28e9f64c2d0e1e1c5997c3e
RneFreeAlphabet.Complete|RneFree.Bad.neg|constructor:RneFree.Bad:3:1:1:false|semireducible|[]|none|450146491e4e340553ee333df5a30fea
RneFreeAlphabet.Complete|RneFree.Bad.pos|constructor:RneFree.Bad:2:1:1:false|semireducible|[]|none|5f714007eb3a5d3f299a2e9f36d8111c
RneFreeAlphabet.Complete|RneFree.Bad.recOn|def:abbrev:safe|reducible|[]|none|061d2ac0c4b95ef64194af52c7b8f291
RneFreeAlphabet.Complete|RneFree.Bad.rec|recursor:1:0:1:4:false:false|semireducible|[]|none|a40ef82763b7f699831b2e7dcb087865
RneFreeAlphabet.Complete|RneFree.Bad.zero|constructor:RneFree.Bad:0:1:1:false|semireducible|[]|none|2dc037bf9c0a032404377a1718687b5b
RneFreeAlphabet.Complete|RneFree.Bad|inductive:1:0:false:false:0:false:[RneFree.Bad.zero, RneFree.Bad.mixed, RneFree.Bad.pos, RneFree.Bad.neg]|semireducible|[]|none|3ea2230c07d40c4315bb41adf903d899
RneFreeAlphabet.Complete|RneFree.FreeZeq|def:regular15:safe|semireducible|[]|none|98f7599a6276b1883628e31652eaccbf
RneFreeAlphabet.Complete|RneFree.FreeZ|def:regular15:safe|semireducible|[]|none|2dfe55edb2326b55441ef39452070a24
RneFreeAlphabet.Complete|RneFree.InZ|def:regular2:safe|semireducible|[]|none|8421ff6b268dffc91b08339f50884ad6
RneFreeAlphabet.Complete|RneFree.SameZ|def:regular14:safe|semireducible|[]|none|242eadd462b7b00c2b303648694b14ee
RneFreeAlphabet.Complete|RneFree.all_dn._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|ac6c09fce969e2b0b16d47ef96c516a2
RneFreeAlphabet.Complete|RneFree.all_dn._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|fec9cbdb8498cdf8c059c970bc0c9a7f
RneFreeAlphabet.Complete|RneFree.all_dn|theorem|semireducible|[]|propext+Quot.sound|3c6bcb946628b6f4041b2308f10f3d8c
RneFreeAlphabet.Complete|RneFree.all_up._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|844ce932050e72c2a8781869b9ee4b56
RneFreeAlphabet.Complete|RneFree.all_up._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|e2b394251bfb347ff6ed57307295769f
RneFreeAlphabet.Complete|RneFree.all_up|theorem|semireducible|[]|propext+Quot.sound|ee7a9556e317569f755f7706172fea55
RneFreeAlphabet.Complete|RneFree.collision|theorem|semireducible|[]|propext+Quot.sound|8e369c131af0dbc214a04a4f5340e8bd
RneFreeAlphabet.Complete|RneFree.complete_equal_length|theorem|semireducible|[]|propext+Quot.sound|88d6d17388f3bfc746020ef48d80f8ac
RneFreeAlphabet.Complete|RneFree.complete|theorem|semireducible|[]|propext+Quot.sound|282ad666d3e106281bbed425e4034470
RneFreeAlphabet.Complete|RneFree.dn.eq_1|theorem|semireducible|[]|none|b8d646892c40f18be74724d43a36ab44
RneFreeAlphabet.Complete|RneFree.dn_inj._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|66b0bc4d1c745e333d224e24ba00e6e7
RneFreeAlphabet.Complete|RneFree.dn_inj|theorem|semireducible|[]|propext+Quot.sound|d2b1428e21e86b3a093c0db95823728c
RneFreeAlphabet.Complete|RneFree.dn|def:regular5:safe|semireducible|[]|none|20560b55a67f40a083b63521ceb1e708
RneFreeAlphabet.Complete|RneFree.fp32_down._proof_1_1|theorem|semireducible|[]|none|3451f8b608028e1f6a99d9f5bb1ec439
RneFreeAlphabet.Complete|RneFree.fp32_down|theorem|semireducible|[]|none|3451f8b608028e1f6a99d9f5bb1ec439
RneFreeAlphabet.Complete|RneFree.free_of_good._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|5f220d831d44638642b20a04180a4ffc
RneFreeAlphabet.Complete|RneFree.free_of_good._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|01cc9938ea6038bdc45b9f15e2a599ad
RneFreeAlphabet.Complete|RneFree.free_of_good._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|b08793bf17daf1a1c4fe8952b05aa601
RneFreeAlphabet.Complete|RneFree.free_of_good._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|89796697c82f1ac94a7d895bf7290158
RneFreeAlphabet.Complete|RneFree.free_of_good|theorem|semireducible|[]|propext+Quot.sound|4490ca039ceed5b4b861579287ae0a43
RneFreeAlphabet.Complete|RneFree.scan|theorem|semireducible|[]|propext|bb1ebd9df5e0caa444e00263446cfcc2
RneFreeAlphabet.Complete|RneFree.serialZ._f|def:abbrev:safe|reducible|[]|none|ab262fb0ec2206075f13a6b7906cc55e
RneFreeAlphabet.Complete|RneFree.serialZ._sunfold|def:regular14:safe|semireducible|[]|none|f047cf5283581063ed892cac13ab2287
RneFreeAlphabet.Complete|RneFree.serialZ._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|0e7fa1f87a12571ef1e9c2bdbc5e9504
RneFreeAlphabet.Complete|RneFree.serialZ.eq_1|theorem|semireducible|[]|none|4d34192f4e0b213424be9531679755a4
RneFreeAlphabet.Complete|RneFree.serialZ.eq_2|theorem|semireducible|[]|none|717e7d0742ecc17981f0ee12593526af
RneFreeAlphabet.Complete|RneFree.serialZ.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|11a284945feda9a95b1c210ad01449bf
RneFreeAlphabet.Complete|RneFree.serialZ_eq._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|9cb588cd3d5fdb0014b8a44e5fb3c6e6
RneFreeAlphabet.Complete|RneFree.serialZ_eq|theorem|semireducible|[]|propext+Quot.sound|0c70316bdc6d724b20b883c83e7f2bc7
RneFreeAlphabet.Complete|RneFree.serialZ|def:regular13:safe|semireducible|[]|none|ef340255370c8b0cc3fcee7eeb79ae32
RneFreeAlphabet.Complete|RneFree.signs._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|1598cbad24f18230808623632a1823c2
RneFreeAlphabet.Complete|RneFree.signs._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|2e13b2c29dd4937feebfca9c3afba51d
RneFreeAlphabet.Complete|RneFree.signs|theorem|semireducible|[]|propext+Quot.sound|39e1fab2a666056d78be610e1b510c6a
RneFreeAlphabet.Complete|RneFree.srun_dn|theorem|semireducible|[]|none|c642dd02cd68337c055966e9eb84f412
RneFreeAlphabet.Complete|RneFree.srun_up|theorem|semireducible|[]|none|04e94eea20e23ed35a363f99a153495b
RneFreeAlphabet.Complete|RneFree.up.eq_1|theorem|semireducible|[]|none|a012416acd58d46c0081b0d5f3f73db8
RneFreeAlphabet.Complete|RneFree.up_inj|theorem|semireducible|[]|none|12a436b79beb1a2e80d05c5c39861bcd
RneFreeAlphabet.Complete|RneFree.up|def:regular2:safe|semireducible|[]|none|3e10e19c09ffaa834f0f80273a1d38c4
RneFreeAlphabet.Complete|RneFree.zero_same._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8eb7024e8e056027a7eaa8cf1c1ace0c
RneFreeAlphabet.Complete|RneFree.zero_same|theorem|semireducible|[]|propext+Quot.sound|c44fb92c7f5997af43da485a63704f9c
RneFreeAlphabet.Count|RneFree.Double.Exact|def:regular11:safe|semireducible|[]|none|ce8b7a9fef33b78d2b3f104c647b6dfb
RneFreeAlphabet.Count|RneFree.Double.Has.cast|theorem|semireducible|[]|none|87751bf38450625f3298b039ddfa08a2
RneFreeAlphabet.Count|RneFree.Double.Has.join|theorem|semireducible|[]|propext+Quot.sound|83b473a6da40a4f00e92aa6975300d83
RneFreeAlphabet.Count|RneFree.Double.Has.pre.match_1_1|def:abbrev:safe|instanceReducible|[]|none|75f30b848a0ea7a0e5534a7cc08143e2
RneFreeAlphabet.Count|RneFree.Double.Has.pre.match_1_3|def:abbrev:safe|instanceReducible|[]|none|a00f95a22fafba7b33dc1816600abe71
RneFreeAlphabet.Count|RneFree.Double.Has.pre|theorem|semireducible|[]|propext+Quot.sound|c5b8c144b18f60a35d97c4580abf294d
RneFreeAlphabet.Count|RneFree.Double.Has.two._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|080e0face02dd6bb085b7a3fbc3f2f78
RneFreeAlphabet.Count|RneFree.Double.Has.two|theorem|semireducible|[]|propext+Quot.sound|149b93fef84322651efdff2be508b4d6
RneFreeAlphabet.Count|RneFree.Double.Has|def:regular4:safe|semireducible|[]|none|e3ee3fbd0be044119e8db4343b10c310
RneFreeAlphabet.Count|RneFree.Double.I.eq_1|theorem|semireducible|[]|none|fed50a151d56a786d04c7a5509ba7a0c
RneFreeAlphabet.Count|RneFree.Double.I|def:regular13:safe|semireducible|[]|none|b2d5e595ea28079085967d590726c9dc
RneFreeAlphabet.Count|RneFree.Double.K|def:regular14:safe|semireducible|[]|none|2f9739438383f19fda79706af1060fd2
RneFreeAlphabet.Count|RneFree.Double.Pre|def:regular1:safe|semireducible|[]|none|d56bf9b9e818414b2631cd85c2d164f5
RneFreeAlphabet.Count|RneFree.Double.Six._sizeOf_1|def:abbrev:safe|semireducible|[]|none|684f11b4b6aa14d544c14ff113849d30
RneFreeAlphabet.Count|RneFree.Double.Six._sizeOf_inst|def:abbrev:safe|instanceReducible|[]|none|76b58c6b1bd9f0b9720e02e488f168a8
RneFreeAlphabet.Count|RneFree.Double.Six.casesOn|def:abbrev:safe|reducible|[u]|none|997eeb41796f341a180fd666ce0b5ef5
RneFreeAlphabet.Count|RneFree.Double.Six.ctorIdx|def:regular1:safe|semireducible|[]|none|9c470851700d94b5d8dc521f5704d30a
RneFreeAlphabet.Count|RneFree.Double.Six.f|def:abbrev:safe|reducible|[]|none|c82e85b28839adea34cabdd7d812c397
RneFreeAlphabet.Count|RneFree.Double.Six.h|def:abbrev:safe|reducible|[]|none|9f05b2d5e13a24d4cc40a642c444e28a
RneFreeAlphabet.Count|RneFree.Double.Six.j|def:abbrev:safe|reducible|[]|none|621a67ab3b08e268160e501b606ccb6a
RneFreeAlphabet.Count|RneFree.Double.Six.k|def:abbrev:safe|reducible|[]|none|17bdb5ccbcf254d188ef226ebcd2d097
RneFreeAlphabet.Count|RneFree.Double.Six.l|def:abbrev:safe|reducible|[]|none|1178f71dbcdcf9f1227b0da20e5f1384
RneFreeAlphabet.Count|RneFree.Double.Six.mk._flat_ctor|def:abbrev:safe|semireducible|[]|none|9322099c953e62d310e070a53979769f
RneFreeAlphabet.Count|RneFree.Double.Six.mk.injEq|theorem|semireducible|[]|propext|9a98ec3b860fa34cd2b4dd0b9de9b2ef
RneFreeAlphabet.Count|RneFree.Double.Six.mk.inj|theorem|semireducible|[]|none|034792d74fae392cb214e0fc9b7d2661
RneFreeAlphabet.Count|RneFree.Double.Six.mk.noConfusion|def:abbrev:safe|reducible|[u]|none|76771cf41ab94cd9701ca9d48dc57479
RneFreeAlphabet.Count|RneFree.Double.Six.mk.sizeOf_spec|theorem|semireducible|[]|none|73b1dd6fde15287cc8e0acbf795475bf
RneFreeAlphabet.Count|RneFree.Double.Six.mk|constructor:RneFree.Double.Six:0:0:6:false|semireducible|[]|none|e928fc2e3717d50312c8913ce2f0d536
RneFreeAlphabet.Count|RneFree.Double.Six.m|def:abbrev:safe|reducible|[]|none|f0331b79524e9f7e4a8ae3bb4c12a699
RneFreeAlphabet.Count|RneFree.Double.Six.noConfusionType|def:abbrev:safe|reducible|[u]|none|17df2655124e5c93434ee4d52ee66bbf
RneFreeAlphabet.Count|RneFree.Double.Six.noConfusion|def:abbrev:safe|reducible|[u]|none|f8146c05d15d572a61412155089bffe0
RneFreeAlphabet.Count|RneFree.Double.Six.recOn|def:abbrev:safe|reducible|[u]|none|5f94f88ace1c0dea0d56805fd6750b30
RneFreeAlphabet.Count|RneFree.Double.Six.rec|recursor:0:0:1:1:false:false|semireducible|[u]|none|0f91905bdc93086edf6852def7c62c80
RneFreeAlphabet.Count|RneFree.Double.Six|inductive:0:0:false:false:0:false:[RneFree.Double.Six.mk]|semireducible|[]|none|e0f15fb5079f608a792d294b6478737a
RneFreeAlphabet.Count|RneFree.Double.W|def:abbrev:safe|reducible|[]|none|3b8c51dfa9e9dd13a893aeb1e4684938
RneFreeAlphabet.Count|RneFree.Double.branch|theorem|semireducible|[]|propext+Quot.sound|cd1a96060a021b393d0cbb8c760342f4
RneFreeAlphabet.Count|RneFree.Double.count._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e3884bad29124a2d9d90ea2507467308
RneFreeAlphabet.Count|RneFree.Double.count._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|07ce2d1c06ad2e681499e64561fc72ea
RneFreeAlphabet.Count|RneFree.Double.counts._f|def:abbrev:safe|reducible|[]|none|c9f6a98bd44f241f6a8021f1cfeecec1
RneFreeAlphabet.Count|RneFree.Double.counts._sunfold|def:regular4:safe|semireducible|[]|none|b5fec2a3a4755ee1f9fffd5ae223740c
RneFreeAlphabet.Count|RneFree.Double.counts._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|9b34d6f4479cca7e0840c522e0962570
RneFreeAlphabet.Count|RneFree.Double.counts.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|e39b4a7bf09238c50a2443bf550a4062
RneFreeAlphabet.Count|RneFree.Double.counts|def:regular3:safe|semireducible|[]|none|428d4b805eaf6e61cbe49ed1bf2ee42b
RneFreeAlphabet.Count|RneFree.Double.count|theorem|semireducible|[]|propext+Quot.sound|56a41e30c5b5a3e3f30c8666b3a2142c
RneFreeAlphabet.Count|RneFree.Double.exactBranch._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|cade7d91c1826e9212e9a20cd6f2e8f6
RneFreeAlphabet.Count|RneFree.Double.exactBranch|theorem|semireducible|[]|propext+Quot.sound|493f201eff957c05daa0f394a8eb807e
RneFreeAlphabet.Count|RneFree.Double.examples._proof_1_1|theorem|semireducible|[]|none|e38dbfc05e44463079ceea82759ef044
RneFreeAlphabet.Count|RneFree.Double.examples|theorem|semireducible|[]|none|e38dbfc05e44463079ceea82759ef044
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|e270a01329f33843a9211ca9f1154362
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|d9c046594e191668061c1ea0749420cc
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|6a66144b5ae76d0382a1822f6d108f7c
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|572b1e7946e79c1aa5916c1db550eb97
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|21f92f448325659cd768375e7abffc5d
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|cc902120fe5ae30437a8f8b9414d1f57
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|7e2ca7bfac006942b51f4ccff55043e9
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|1846193578dee008235a3478b37112ed
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|11125ecd8193579ff3fc1b27495f7c72
RneFreeAlphabet.Count|RneFree.Double.fork._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|131d44e1d01dcb4b69ba1700880f6818
RneFreeAlphabet.Count|RneFree.Double.fork|theorem|semireducible|[]|propext+Quot.sound|2b3d7b32d92da124869d3cd3cda84866
RneFreeAlphabet.Count|RneFree.Double.initI|theorem|semireducible|[]|propext+Quot.sound|ae364e4a6c7830f96b42c31a1a3b20c2
RneFreeAlphabet.Count|RneFree.Double.locked._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|cade7d91c1826e9212e9a20cd6f2e8f6
RneFreeAlphabet.Count|RneFree.Double.locked|theorem|semireducible|[]|propext+Quot.sound|7b6f685a8cc0c257d7a2051ca41b9ae2
RneFreeAlphabet.Count|RneFree.Double.one|theorem|semireducible|[]|propext|f554dc5d9b3d26389a59dc63f0bd98f1
RneFreeAlphabet.Count|RneFree.Double.pending._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|2713b37427af835a549c824bbae82692
RneFreeAlphabet.Count|RneFree.Double.pending._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|b80503777aa7c17a44da4bb0cfdcd34e
RneFreeAlphabet.Count|RneFree.Double.pending._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|174185f2f91608fdf723165dbc1e554a
RneFreeAlphabet.Count|RneFree.Double.pending._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b6148bd49ce99d043bc2704bba49ae4f
RneFreeAlphabet.Count|RneFree.Double.pending|theorem|semireducible|[]|propext+Quot.sound|61fb0b7e8b66afc9a7d2982cf7801218
RneFreeAlphabet.Count|RneFree.Double.six._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e3884bad29124a2d9d90ea2507467308
RneFreeAlphabet.Count|RneFree.Double.six._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|02e681c2e8f4a88262423b05ed716a53
RneFreeAlphabet.Count|RneFree.Double.six|theorem|semireducible|[]|propext+Quot.sound|53b1cd76cf4435c26ac60757660f3eef
RneFreeAlphabet.Count|RneFree.Double.step._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|b8b6c031a47693ead4e7e2716c2c0e03
RneFreeAlphabet.Count|RneFree.Double.step._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|3f05f352c8c30fb5a40e0a84ff3cf4ce
RneFreeAlphabet.Count|RneFree.Double.step._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|e0bc3f4968bfc09e0bd57f0b0ac900c5
RneFreeAlphabet.Count|RneFree.Double.step._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|7c25a2471279294c28c5c795fc99c0f4
RneFreeAlphabet.Count|RneFree.Double.step|theorem|semireducible|[]|propext+Quot.sound|4e08e777b0d8f378c5540f48119598eb
RneFreeAlphabet.Decode|RneFree.Path._f|def:abbrev:safe|reducible|[]|none|bfa5787cde0e4a28960717dc6719a8b6
RneFreeAlphabet.Decode|RneFree.Path._sunfold|def:regular11:safe|semireducible|[]|none|434691217d8aeb50393fbe8090cac8e0
RneFreeAlphabet.Decode|RneFree.Path._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|aaa2114b041171b3ee0d49a93b61c606
RneFreeAlphabet.Decode|RneFree.Path.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|c6f3e9ca3201d8697689cdd9a2f77b02
RneFreeAlphabet.Decode|RneFree.Path|def:regular10:safe|semireducible|[]|none|d9d1a0266637d896d20f7b69b3af442a
RneFreeAlphabet.Decode|RneFree.Sil|def:regular10:safe|semireducible|[]|none|75b4995d1862138c974b9e4c5ae627eb
RneFreeAlphabet.Decode|RneFree.decode._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|447624c4531ea0a94d9374eeb82d7af3
RneFreeAlphabet.Decode|RneFree.decode._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|9e32eb09de08cc7961a8a608818b887e
RneFreeAlphabet.Decode|RneFree.decode._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|61a98e031091a3cb9bec235c305a7f82
RneFreeAlphabet.Decode|RneFree.decode._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|41ffddbb09874e8e788db89249972164
RneFreeAlphabet.Decode|RneFree.decode._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|72a35aaae2eb2bfe9becea834658ae36
RneFreeAlphabet.Decode|RneFree.decode._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|4aa57432383d947b8921fe6b393edc7b
RneFreeAlphabet.Decode|RneFree.decode._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|41e0003546dd60943f48bd50e7481765
RneFreeAlphabet.Decode|RneFree.decode._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|a096f20deb0298b5384d817e187ac33a
RneFreeAlphabet.Decode|RneFree.decode._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|2c872700ba98fa8b9968f8439aa00523
RneFreeAlphabet.Decode|RneFree.decode._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|67ea4ec6368a6d63cba74ce8a14364fd
RneFreeAlphabet.Decode|RneFree.decode|theorem|semireducible|[]|propext+Quot.sound|5a30a51ce593d2c315f86f38f37218d2
RneFreeAlphabet.Decode|RneFree.orb0_inj|theorem|semireducible|[]|propext|fe41fcc47b63e7fc43367826764e58f8
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|d3dfdb14f2f4c016ba651b6b911f913e
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|9e74ca81d1ed2d6fadbbea64a61a47ec
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|c214dbd3cdf846cdec55a6f1cf982a4c
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|87d187268bdef5a3853a5e7f8ac510b6
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|2e951b268739e27466ec64ec3b9a7a1e
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|57e795fe2ad49f94aa5ac28733e2bc3c
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|7eaa2868a38d1dcc558aec9243af8378
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|7089b0e1d95d5b4f44874997b5439e53
RneFreeAlphabet.Decode|RneFree.orb_shift._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|5e61c914561c8a49c88c07beafe8418c
RneFreeAlphabet.Decode|RneFree.orb_shift|theorem|semireducible|[]|propext+Quot.sound|50ffe6924b943261fdb42cc731b6a7af
RneFreeAlphabet.Decode|RneFree.rst_zero|theorem|semireducible|[]|propext|76cece3e2b49f24c8a7f546a7b43b277
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|8c8289f18f4b3beb436ccb119dfc8879
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|760019df26493df93dadf920f98733a7
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|f60c768071e35a48d6c89447f2825bc9
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e5fe33261a4077974d6450bd948e3d91
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|3d157a4483fc05069dd6fa1ef8a0bebf
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|673c7cfbd1b53b1bdb198e0761aea12f
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|3dddfc074a1a6bc88b7d397d0fcf56be
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|3fddbcc95f021b0f9c85bae19f4831af
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|46fe8dcaaf4d5cf5a574ea9cde13b466
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|57ca5f1ea65a72b54625720f47b3574b
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|6ebd7446f0fae3790a50cde82d8fb682
RneFreeAlphabet.Decode|RneFree.sil_iff._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|252fadc2a4bace9e3f85757b48004a02
RneFreeAlphabet.Decode|RneFree.sil_iff|theorem|semireducible|[]|propext+Quot.sound|ca2dfb56ca34e567b182a7327ca4b7e7
RneFreeAlphabet.Decode|RneFree.sync._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|7a57e2a78fed03927b5a6664b10a5393
RneFreeAlphabet.Decode|RneFree.sync._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|f76acf87db341d10c596eb414503052c
RneFreeAlphabet.Decode|RneFree.sync._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|83e4cca00043b0c78e45c328d5369f56
RneFreeAlphabet.Decode|RneFree.sync._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|084da82586d1dd325648d909de4b8480
RneFreeAlphabet.Decode|RneFree.sync|theorem|semireducible|[]|propext+Quot.sound|753f19ac2cf900ff099c58d9afb382aa
RneFreeAlphabet.Decode|RneFree.walk._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|ae6c8ff83b16cdc86344c296d249c24c
RneFreeAlphabet.Decode|RneFree.walk._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|8dbe840249b03dfeea49f79937dd4183
RneFreeAlphabet.Decode|RneFree.walk._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|56511e32d1e60a9bff5bb87f7ccda390
RneFreeAlphabet.Decode|RneFree.walk._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|aa5fbe021224b56436158d5b70bd976a
RneFreeAlphabet.Decode|RneFree.walk._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|21e422cef6ef16ae0ed754a2408ef81d
RneFreeAlphabet.Decode|RneFree.walk._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|7ae012e225a880d17db11037cc92fe3b
RneFreeAlphabet.Decode|RneFree.walk._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|d58ac9861cf190731994bdd9efd60c54
RneFreeAlphabet.Decode|RneFree.walk._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|439cd91531a69f5bc250e9c050cb2ca3
RneFreeAlphabet.Decode|RneFree.walk._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|2acb5622085c4f0ab9a04cd3895477bb
RneFreeAlphabet.Decode|RneFree.walk._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|5fc36b22241470512c8bb6f0ea93b1a0
RneFreeAlphabet.Decode|RneFree.walk._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|23b272af87e16684991eeced373ad6a2
RneFreeAlphabet.Decode|RneFree.walk|theorem|semireducible|[]|propext+Quot.sound|5e74cb9db3db181919c2ed4860db2c7b
RneFreeAlphabet.DownwardChain|RneFree.Neg.block._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|a51fba0174b28539c3f332157f2e3a84
RneFreeAlphabet.DownwardChain|RneFree.Neg.block._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|8b35a465e0acef4e26590d5952bccea3
RneFreeAlphabet.DownwardChain|RneFree.Neg.block._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|e91d86fdb9d4d27d461a78a787450315
RneFreeAlphabet.DownwardChain|RneFree.Neg.block._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|5441a339a9430fa9f75ddc067ab58744
RneFreeAlphabet.DownwardChain|RneFree.Neg.block._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|7bab4486b8a6e2709eec860c1e1fa08b
RneFreeAlphabet.DownwardChain|RneFree.Neg.block._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|d1aa957f1747f3efa695cebaa30dbe52
RneFreeAlphabet.DownwardChain|RneFree.Neg.block._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|fe87f1354dc8efcb36327633d71fad74
RneFreeAlphabet.DownwardChain|RneFree.Neg.block|theorem|semireducible|[]|propext+Quot.sound|c902ccced6f6c91051765b710bcc6f8c
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|6a0e27a208704935be83011e81744668
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|4d45830329e062daf33379a05e654184
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|6746ec941a4f48de9501c218dbe61dba
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|87f2ce616e4c0961af5a46d78fcfacf0
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|feb992aeb832fadc93595d9b14680cce
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|7686a22d0f2cf3a6f419d644e58dc32d
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|76876b0e054ddb06a53057328cf2ac5f
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|8433d071a4aaa045a83a4edc1eedd617
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|2ffc53975e708fac972376f243447530
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|0406b0a2eea547e1dcc9d35a1a14b1d0
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e9deba70311c34afabe17c2b4eaecdc1
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|653b03f955662aa0c7d4dd9ab915500a
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|1559a55c7adbd00347845206b18acf4c
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|99524054107a4466be7b4030bfefc43f
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|6d47c61a846138509bccf3d63f36addb
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|a83c4db3ece30e2acd1fb227c00143f1
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|2bb1f626bff5f9c600d0f97aaf53a8da
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|1af6ec44907236139590809ee3211782
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|26126d72b8f96853f0719f7c33d3da41
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|6b0adefde5f9fe66d4f40fb39454c9d2
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|d6220ecbcac12b7b2920230dcb813892
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|06e77001be1caa59f1e4134e3c44ae7d
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|4785d4e514068161662e3abe76397a0a
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|388fe1ea8aaa9cec1065b5b5ec30f456
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|543f64e66aa65198fe2692b56f0155ba
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|bf7f43832216b289757d780e074e5c83
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|e423c14d9e59f1fb82b22be639591e66
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|f433ec72059cce61abe55376dddc9c4e
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|a094c161aaeba516af0af37f37fa159c
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|1a70adb9ae36c416b0b53fc928b62900
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|d16f41d0f548ba05146308e2e424ae5f
RneFreeAlphabet.DownwardChain|RneFree.Neg.chain|theorem|semireducible|[]|propext+Quot.sound|81ee9006b7f5c7a136dce6f3344b379e
RneFreeAlphabet.DownwardChain|RneFree.Neg.cor4_ge._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|b3ea08626f3477bedac2a416ed0b7899
RneFreeAlphabet.DownwardChain|RneFree.Neg.cor4_ge._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|16c6f9804d06c7285223ddaac2c05999
RneFreeAlphabet.DownwardChain|RneFree.Neg.cor4_ge._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|d71d847d55cd1293b6acb2a458f5c3a3
RneFreeAlphabet.DownwardChain|RneFree.Neg.cor4_ge._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|0df588e4038255a58c659791c0bf966e
RneFreeAlphabet.DownwardChain|RneFree.Neg.cor4_ge|theorem|semireducible|[]|propext+Quot.sound|aa183bf9fc8950b629e81a7f2a5d546c
RneFreeAlphabet.DownwardChain|RneFree.Neg.decB._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4978fc5701621cd0a2fd11f9dde9627c
RneFreeAlphabet.DownwardChain|RneFree.Neg.decB._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|861a9ed7c3f4b57361ba2720c88b1e70
RneFreeAlphabet.DownwardChain|RneFree.Neg.decB._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|26e9a5ceb43611c4e6ac586adbb7dfdd
RneFreeAlphabet.DownwardChain|RneFree.Neg.decB._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|a8bf726d21ab2bea3cf228a8a6a453ef
RneFreeAlphabet.DownwardChain|RneFree.Neg.decB._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|8fb8f8fe7a31b4748c92563de2648f97
RneFreeAlphabet.DownwardChain|RneFree.Neg.decB|theorem|semireducible|[]|propext+Quot.sound|b0b7cbbd2f61568f76ef51e1381e4b28
RneFreeAlphabet.DownwardChain|RneFree.Neg.next3._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|b3ea08626f3477bedac2a416ed0b7899
RneFreeAlphabet.DownwardChain|RneFree.Neg.next3._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|03d9f5b32924b511c280cae2dd005995
RneFreeAlphabet.DownwardChain|RneFree.Neg.next3._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|ac7483ad6fed8c1fccda5ecd5015b271
RneFreeAlphabet.DownwardChain|RneFree.Neg.next3._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b50c263a2a38b32b35a40216d84d9bc2
RneFreeAlphabet.DownwardChain|RneFree.Neg.next3|theorem|semireducible|[]|propext+Quot.sound|ddc1efb4396ab31ffdec7b7de249fd46
RneFreeAlphabet.DownwardConverse|RneFree.Neg.Eg|def:regular14:safe|semireducible|[]|none|38ba0fd1c36f9ecc034ef8a1e56ef0de
RneFreeAlphabet.DownwardConverse|RneFree.Neg.Good|def:regular12:safe|semireducible|[]|none|d0cf442d3fbf86675e3bdbe233b3477f
RneFreeAlphabet.DownwardConverse|RneFree.Neg.NSame|def:regular14:safe|semireducible|[]|none|b6ef76fda3c0405e136e3589184671e4
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_core|theorem|semireducible|[]|propext+Quot.sound|6d9866dda545edd604d051075de1c0dc
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|19dface43afb79babca54604351e66a8
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|231e3e596823b455efc07709174d66f3
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|a3c22a368627f0b97f0304ef9b1a38de
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|fe13b1522790b1e43da007686b5decc4
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|c5bfb7af44838a854c24414a1f71da58
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|2fe6d7c390d9029a22fce0b23eba20da
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|dc68fc430ac1341ca8b0ff53f06d3cf8
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|0bd7dcadd7f4c9552dff1c8f3c0116f4
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|a6e5d5447da0967038ee631500b6e6b2
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|28ceabc52fa4bbf22dbad046ba83b6dd
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8c05c40313e661ccc58fa11a054699d4
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|d2276118ca0e8632be399f8698663889
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|1922c6242d85a25e48b390ae76b0e746
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|c96dfe4f86165324cf0f9109c242d8f9
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|52602892188c40e5a6c4674cf2c95206
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|3dd8c932c7917b908e9829430ef1e187
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|a4fb775f97ae016c98fc088f87fc4644
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|8f6afb542706265a42129d8493c556a4
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|3bcbd7a1dffda8614e1082d908d0552c
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|474bc579fc3c6a26431cbfe57826062c
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|37e56bedc9b233d4c01ab1ee5ed79429
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|bf858da3287e4273155a1a1807996f89
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|a7d304ce5d69c44f7c67cd0842583b6f
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|c5a08fe680e4d386450c1d3f7b248d39
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|3550fbd2bc4851beace89841d3dec175
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|56919ab6b87e23dffee659656b989e0c
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|22f88fe6eba3ceada15fa2c10ee886e5
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_35|theorem|semireducible|[]|propext+Quot.sound|10685e23819706b1d1eefc10d1e8acaa
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_36|theorem|semireducible|[]|propext+Quot.sound|9a000a82c224cf9e1f817ffb054bbc15
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_37|theorem|semireducible|[]|propext+Quot.sound|bec6482650b71000ed2a5b9467b5145c
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_38|theorem|semireducible|[]|propext+Quot.sound|5d691a91c14ffb26e56bcf17dc6420ce
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_39|theorem|semireducible|[]|propext+Quot.sound|5ef823f8a564ecd196c06d45ea82872c
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|ccb4f8375478393b8c73bcb7474e454d
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_40|theorem|semireducible|[]|propext+Quot.sound|6a5e2776e737842a82fdaf2088b099be
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_41|theorem|semireducible|[]|propext+Quot.sound|05f06f638f6848b2aef80bd710a73a66
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_42|theorem|semireducible|[]|propext+Quot.sound|cc83568a29faf8c808eb6705b12c34d2
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_43|theorem|semireducible|[]|propext+Quot.sound|375a154ffcab9e71602c70207d93319e
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_44|theorem|semireducible|[]|propext+Quot.sound|02536f1fbd4ea2062f33ec239bb15cd4
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_45|theorem|semireducible|[]|propext+Quot.sound|94647670206efd733106474b06996ae9
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_46|theorem|semireducible|[]|propext+Quot.sound|26a6e1d07b9f8ed5aa1519e32e0f0b02
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_47|theorem|semireducible|[]|propext+Quot.sound|2da7eb14a1dc9f25d4068dfc328b0a77
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_48|theorem|semireducible|[]|propext+Quot.sound|46b02495a3579e9cd273700f456e3d1b
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_49|theorem|semireducible|[]|propext+Quot.sound|0372d012e9685e119c32379130b3ecaf
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|9ec9fc684eedfdf59bea7640a62a0b54
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_50|theorem|semireducible|[]|propext+Quot.sound|f4019e7b1abd30be5514f6eaf103b401
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_51|theorem|semireducible|[]|propext+Quot.sound|50babb93261d54771bd29cb2e019372a
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_52|theorem|semireducible|[]|propext+Quot.sound|87319b6dbcb7938438f22c572949d43f
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_53|theorem|semireducible|[]|propext+Quot.sound|c343caff8a09c535fe53be5ef5aeedac
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_54|theorem|semireducible|[]|propext+Quot.sound|c3ff4069709565b983ef1df1e29cbea8
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_55|theorem|semireducible|[]|propext+Quot.sound|f773699f378ef242d2caf6939df0cc12
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|1ef77d0de175fb8ee9162de88c9927aa
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|4f59bf172ee16e6fb926636e2a006b99
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|1f1c174545cc60c64e74c05205618062
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|a37ec92c0d26c8c121107eb69520c6fa
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|6c57761800284298ff16d22d4e0ec367
RneFreeAlphabet.DownwardConverse|RneFree.Neg.coll_of_npattern|theorem|semireducible|[]|propext+Quot.sound|bbc523d7a78d4650082d25cb4f0987b8
RneFreeAlphabet.DownwardConverse|RneFree.Neg.eg_of_cor._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|b81ec410c729172362adfcd0f5fe1dd2
RneFreeAlphabet.DownwardConverse|RneFree.Neg.eg_of_cor._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|62afa4cdc684a12f498521f0e2e71f86
RneFreeAlphabet.DownwardConverse|RneFree.Neg.eg_of_cor._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|1ad568eb6786d271d92b030c024d1430
RneFreeAlphabet.DownwardConverse|RneFree.Neg.eg_of_cor._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|cfcdadde6912bc7de84ee7abe2487d7c
RneFreeAlphabet.DownwardConverse|RneFree.Neg.eg_of_cor|theorem|semireducible|[]|propext+Quot.sound|d6bbe956803562b6dc4e722a5ce095af
RneFreeAlphabet.DownwardConverse|RneFree.Neg.good_legal._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|33b1f2efd081b3dfb76da8e5c06f73af
RneFreeAlphabet.DownwardConverse|RneFree.Neg.good_legal|theorem|semireducible|[]|propext+Quot.sound|4ac9e007ea22b1546e2c5ca1bf82f036
RneFreeAlphabet.DownwardConverse|RneFree.Neg.good_odd._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|7e615e3729e3257bb476f7b50e368aa6
RneFreeAlphabet.DownwardConverse|RneFree.Neg.good_odd|theorem|semireducible|[]|propext+Quot.sound|f194d05c432620c52ce903e3184e04a5
RneFreeAlphabet.DownwardConverse|RneFree.Neg.last._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|3aea95cef08b544276562f9ab76706c6
RneFreeAlphabet.DownwardConverse|RneFree.Neg.last|theorem|semireducible|[]|propext+Quot.sound|638fecf0557e2a4454d3bec599a4e5ae
RneFreeAlphabet.DownwardConverse|RneFree.Neg.legal_R._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4c9b3f7a2ce1af375e15805fe2274ccd
RneFreeAlphabet.DownwardConverse|RneFree.Neg.legal_R|theorem|semireducible|[]|propext+Quot.sound|8c5a2185303a768abeb893ea6b86f6ea
RneFreeAlphabet.DownwardConverse|RneFree.Neg.legal_run|theorem|semireducible|[]|propext+Quot.sound|2e1e955afe6ab0978c3c3ab163b3ae7f
RneFreeAlphabet.DownwardConverse|RneFree.Neg.nrun_app|theorem|semireducible|[]|none|8ed71a594ba169ed2cff8ea59dcc7be7
RneFreeAlphabet.DownwardConverse|RneFree.Neg.swap|theorem|semireducible|[]|propext+Quot.sound|7b1db6fe41722e62e734ef3f88f62f12
RneFreeAlphabet.DownwardConverse|RneFree.Neg.tot_rep2._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8cb34382b5ecdf72d19e3ea279cac7f7
RneFreeAlphabet.DownwardConverse|RneFree.Neg.tot_rep2|theorem|semireducible|[]|propext+Quot.sound|acb953668b327cb4e612cb7813d34d4a
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|0474be5d0c1c7fbc242e625475ad6061
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|d681aee09d40ec98c146a18a55d8ef6e
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|d01f4900d43e27aeea002b46521b7f44
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|3dd96e72574f171ed6d0a42d4d496d78
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|a7823c3f768223effa9af8f2ba8f286f
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|811f7bfc932156326e917c841e95d12d
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|0b1ec23007d39e395e0f969b2d76c1f1
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|02b1f2629f32a3a909c4d17a0cc9624f
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|d97c7f036ca9972f0bbc96d70a57fd24
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|591e531d1874b5ade01ff12d4612f769
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|a374d78d8dc725da78bf1ad1818b2c76
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|c7792707ad007a2cc963106248f66bf2
RneFreeAlphabet.DownwardConverse|RneFree.Neg.zero_rep|theorem|semireducible|[]|propext+Quot.sound|c7bde3ac94390f8966f328b45a718884
RneFreeAlphabet.DownwardMain|RneFree.Neg.NPattern.mono|theorem|semireducible|[]|none|88c2c3fe3d6ca115c2d1e7b85b3128f1
RneFreeAlphabet.DownwardMain|RneFree.Neg.le_tot._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|95817f65a89fd4275e0a08ebbfa46db3
RneFreeAlphabet.DownwardMain|RneFree.Neg.le_tot._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|544a2808227b7a2f582a974d5f7a7098
RneFreeAlphabet.DownwardMain|RneFree.Neg.le_tot|theorem|semireducible|[]|propext+Quot.sound|cc2bab3bd4614e8fcfc5cd7e7b675926
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_message._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|1df2ff980a62b155930e3c380b737966
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_message._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|dc5ea2a341ad2245dde00ba6abc9e655
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_message|theorem|semireducible|[]|propext+Quot.sound|0023212766ac62067b05f1a255a7cc1f
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|5432de85b1e2edada03730bb0f928dad
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4480c62a1436ffa518b97a7d4766c64b
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|7a315148b0447b9bc066689188f3feea
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|ee313c571afbbaa7ea7139138a54851b
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|636a8d630d3f9f794e0b58f8ad71a04c
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|46d7263cda8daf81c5a7c875d18c2421
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|7f30aba0c86100dad023eedb18922a53
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|128cad967bd164aa501e80ec5468fca5
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|894f21af0b0013c789323bf0cc95662c
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|83899c4730c823cec107ab0b2d3e7b53
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet_sharp|theorem|semireducible|[]|propext+Quot.sound|e0884e58078bad08dd123ddee12e64cb
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_quartet|theorem|semireducible|[]|none|f8145aa58a03f554fa5f3eb770eb58b4
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_range._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|58b5cdd7abaaa1f040bf76d66266bb66
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_range._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|4bda58c5877ce654571710fe66b7e660
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_range._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|44c7cf0658a34e1bbaea02462d7002de
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_range._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|89b5ec327960086290a039276b859e0f
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_range._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|4ee3c48d702cc2911d348779a3a0f01e
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_range._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|d062cda78fd02af06795c34afcb213b7
RneFreeAlphabet.DownwardMain|RneFree.Neg.neg_range|theorem|semireducible|[]|propext+Quot.sound|ce9fa4e119f5c61b5df2e9f8218d9f2e
RneFreeAlphabet.DownwardMain|RneFree.Neg.nfree_iff|theorem|semireducible|[]|propext+Quot.sound|20ef8c793a03c25b884dcb491d87bbb7
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|0d0e2de8738b932dad03242a08d35939
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|7534d62113c4c5eaaf3fd1353e0640cf
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|cf8c93d77c6fe8ced3c74fceca4b1fc6
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|01e8c39413a93ad166dfa325f6e12128
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|3660066cf3badde37c825f9f713f145c
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|eac267a768f8e51a58bc859d6e41a0f1
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|b15fc32c4c52498ffb1c0621255cd210
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|18b9e941094925e757e693196c776386
RneFreeAlphabet.DownwardMain|RneFree.Neg.ninj|theorem|semireducible|[]|propext+Quot.sound|a2d571bb398b0bd2a6f6adfa5bcd7a2a
RneFreeAlphabet.DownwardMain|RneFree.Neg.per._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|6521f4b4e2c34a27a5777fcc66c13d49
RneFreeAlphabet.DownwardMain|RneFree.Neg.per._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|e8e117e265f286b882a75af86e0ca1b5
RneFreeAlphabet.DownwardMain|RneFree.Neg.per|theorem|semireducible|[]|propext+Quot.sound|d4bca563b510a82af6b208955cfcc448
RneFreeAlphabet.DownwardMain|RneFree.Neg.ph_of_same._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c247907e73bfc994f93f595bf518ae27
RneFreeAlphabet.DownwardMain|RneFree.Neg.ph_of_same._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|7dfecc5b54e14b33416f8965ac85b751
RneFreeAlphabet.DownwardMain|RneFree.Neg.ph_of_same|theorem|semireducible|[]|propext+Quot.sound|701e47fe7af02a3aa19e265c8243631a
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|84d8fe7e534fc0db093d35fce2feed77
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|87832faa0dad9312cf10a76eba16a25b
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|b6f80133a082e96d5756e02c7df76839
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|82ba2c84e9db381cd1120e15ef87264b
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|e2b1d6be95d3741e6e0c902515d8201e
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|1f71a07e173430fdcd3d6f7154c63746
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|c0c540d1a6c427780de7b6da549a1e55
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|00f08a9cb5cff338b756699606954a2a
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|45a94502d73e7bbc6bd8bb434e7e24fa
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|3be7f55073848e902098c009f4760939
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|550df33a242e0f5076b01b07aa95836c
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|1994e5f47e05c9da78a3ee2f3d3de1b2
RneFreeAlphabet.DownwardMain|RneFree.Neg.window_ph|theorem|semireducible|[]|propext+Quot.sound|4f670ef56e2d6f780b3849922581eb2d
RneFreeAlphabet.DownwardSparse|RneFree.Neg.Vis|def:regular9:safe|semireducible|[]|none|3831715034e48c309c05d4be37e24b4c
RneFreeAlphabet.DownwardSparse|RneFree.Neg.after._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e37776fb1e9af19ffeaafd2e4c6ad25e
RneFreeAlphabet.DownwardSparse|RneFree.Neg.after._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|d4783f8788cb9686cccb2ba1858fce07
RneFreeAlphabet.DownwardSparse|RneFree.Neg.after._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|5e269ce8d816bb3c3e955b55d77d85db
RneFreeAlphabet.DownwardSparse|RneFree.Neg.after|theorem|semireducible|[]|propext+Quot.sound|993b5c9b675ed780fbe850561410271a
RneFreeAlphabet.DownwardSparse|RneFree.Neg.cor_nil._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|02eb26be3cc1dce2daf2ae476b43da0a
RneFreeAlphabet.DownwardSparse|RneFree.Neg.cor_nil|theorem|semireducible|[]|propext+Quot.sound|4d09272ac07aef40c582fff8ec34e114
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|2f39e760483b8826df4e7a68d9fa80eb
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|fc3b0c6912ae94df3e16e90ff74322e5
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|7a468d2f3aa722a12bf766bb2a25a0da
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|135d7a437385aa9933b1c85d5de4cdf6
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|87310637bb299c520e089b9573d32a46
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|dfe43ab51e13d137ac907ad43ad66bda
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|7a4eb753bf90f6facc74fd115e00fa60
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|6c7beac58eac968182c0631e539b90a8
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|508690783f291f528a71df2bc7b35b44
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|3f275d2921786400ae8cd75800f4ad09
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|51d936eb335749c69a8528b665321db6
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|1584c99385682730cd437ad13ddc48bc
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|82cb569d208faf5177449f3f7aed937d
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|d5c36a99238a8e20adfa091a0ea8cafc
RneFreeAlphabet.DownwardSparse|RneFree.Neg.decA|theorem|semireducible|[]|propext+Quot.sound|4c6d3cefd8fccf40bb2a7916e52da81b
RneFreeAlphabet.DownwardSparse|RneFree.Neg.mul_mod2|theorem|semireducible|[]|propext|73545727acd7fb9223f67cca30ee3457
RneFreeAlphabet.DownwardSparse|RneFree.Neg.mul_mod4|theorem|semireducible|[]|propext|04cc19ca8f11fe2163ca340944431499
RneFreeAlphabet.DownwardSparse|RneFree.Neg.ph_pw._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|425a6e509a43631abab8a0ff9f50a688
RneFreeAlphabet.DownwardSparse|RneFree.Neg.ph_pw._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|0d7b5891087c02110f093b76d9182de5
RneFreeAlphabet.DownwardSparse|RneFree.Neg.ph_pw._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|9d29eae26e50eb9f5a28d47d2092085a
RneFreeAlphabet.DownwardSparse|RneFree.Neg.ph_pw._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|f32956b7681f41975f4058e574752e30
RneFreeAlphabet.DownwardSparse|RneFree.Neg.ph_pw._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|f547d7690e975f7ee8010fae5ae6a6d3
RneFreeAlphabet.DownwardSparse|RneFree.Neg.ph_pw|theorem|semireducible|[]|propext+Quot.sound|ba50fc269791a2ce6960b3800baa51ca
RneFreeAlphabet.DownwardSparse|RneFree.Neg.ph_symm|theorem|semireducible|[]|none|e94984ac737511d0f23b5e0b0f215af3
RneFreeAlphabet.DownwardSparse|RneFree.Neg.vis_use._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|37daece56f1c15dee21639529db5b2a8
RneFreeAlphabet.DownwardSparse|RneFree.Neg.vis_use|theorem|semireducible|[]|propext+Quot.sound|8715b9d811d81caa296f332a880e26bc
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.casesOn|def:abbrev:safe|reducible|[]|none|a2bf303e69859ca37b289863425cfc39
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.n1|constructor:RneFree.Neg.NPattern:0:1:7:false|semireducible|[]|none|97831eea728bb51a9b2644f76c6849c2
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.n2|constructor:RneFree.Neg.NPattern:1:1:11:false|semireducible|[]|none|d9baa1d9886be3b3b400bd602b32d412
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.n3|constructor:RneFree.Neg.NPattern:2:1:7:false|semireducible|[]|none|11db84c7c961c84c0a285f17680bf837
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.n4|constructor:RneFree.Neg.NPattern:3:1:4:false|semireducible|[]|none|1048fe47c8cac7100a2b2233a34d862c
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.n5|constructor:RneFree.Neg.NPattern:4:1:2:false|semireducible|[]|none|63c11196c617f1db6ca9d7b4c6c8b1d0
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.n6|constructor:RneFree.Neg.NPattern:5:1:8:false|semireducible|[]|none|0278b9b867a93cc7061516a223567a9d
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.n7|constructor:RneFree.Neg.NPattern:6:1:12:false|semireducible|[]|none|61be407d36053aa4d237a420bc3340f7
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.recOn|def:abbrev:safe|reducible|[]|none|6bd81e0bb555ed0a4d82d8f865183159
RneFreeAlphabet.Downward|RneFree.Neg.NPattern.rec|recursor:1:0:1:7:false:false|semireducible|[]|none|03446097851c8a4a417639756ae08a5c
RneFreeAlphabet.Downward|RneFree.Neg.NPattern|inductive:1:0:false:false:0:false:[RneFree.Neg.NPattern.n1, RneFree.Neg.NPattern.n2, RneFree.Neg.NPattern.n3, RneFree.Neg.NPattern.n4, RneFree.Neg.NPattern.n5, RneFree.Neg.NPattern.n6, RneFree.Neg.NPattern.n7]|semireducible|[]|none|e702e84a218bbf0a5f2086892607c653
RneFreeAlphabet.Downward|RneFree.Neg.Ph|def:regular15:safe|semireducible|[]|none|4ad489e28b7689814c30fba3025c3803
RneFreeAlphabet.Downward|RneFree.Neg.R_1._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|1abab68b81f42f8f9bce0b45aa11f2e5
RneFreeAlphabet.Downward|RneFree.Neg.R_1|theorem|semireducible|[]|propext+Quot.sound|65147ebb8cc6643ef4caba7dc0856753
RneFreeAlphabet.Downward|RneFree.Neg.R_3._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|48711c666cd955a436a77f16f28a8669
RneFreeAlphabet.Downward|RneFree.Neg.R_3|theorem|semireducible|[]|propext+Quot.sound|4c0720b0aae8b479c8ed95033373d007
RneFreeAlphabet.Downward|RneFree.Neg.R_e._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|94b918c291f281eb601f40906e7f9594
RneFreeAlphabet.Downward|RneFree.Neg.R_e|theorem|semireducible|[]|propext+Quot.sound|f1e3d04366769093cf043e32a71d2db6
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|ed5cc27e4cefe98d308cda2aa5909b74
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|ab65de10c45e8fb1cf77d47665ba3788
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|547bd7973301170cd5d8316d549d0961
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4c36464b41b604574355cfb56b4928f8
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|bcec605c7188585c503592390ddfa3c6
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|eaca223ae2332714ab07b4e5e8a447c8
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|452d1e1a043557a02c87eb26f25bb588
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|03dcc08d8543e5eebba6fb308db8608f
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|e2d49d25a462f1b23352a721c2d79242
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|d108b8f28c21ba60ecd1bfa0b0e02dfd
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|4cd656d64f6ea708f2209faba5490054
RneFreeAlphabet.Downward|RneFree.Neg.clash._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|34a616d0073087d2f88f71ded8e8b0bf
RneFreeAlphabet.Downward|RneFree.Neg.clash|theorem|semireducible|[]|propext+Quot.sound|0babd44068f962dd9ba97bb5cc44883b
RneFreeAlphabet.Downward|RneFree.Neg.cor4._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|bee286a26b1a324fae41ffe23f3d5226
RneFreeAlphabet.Downward|RneFree.Neg.cor4._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|975e5d52b23272539cfb68810f4fbe21
RneFreeAlphabet.Downward|RneFree.Neg.cor4._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|6e6ebff928b8fe3c4995f48d35c6e793
RneFreeAlphabet.Downward|RneFree.Neg.cor4._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|76d1aed6c33bf75dd0d6e20a72eb7f3e
RneFreeAlphabet.Downward|RneFree.Neg.cor4._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|62489f5c694b52f1caed862bd34483ce
RneFreeAlphabet.Downward|RneFree.Neg.cor4|theorem|semireducible|[]|propext+Quot.sound|938f544bcefba7fc091282097d1ae268
RneFreeAlphabet.Downward|RneFree.Neg.cor_cons._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|8888fefa29770d89a23d25b61db40857
RneFreeAlphabet.Downward|RneFree.Neg.cor_cons|theorem|semireducible|[]|propext+Quot.sound|9f0ac6c5a698e3a4e7f739eb2062462a
RneFreeAlphabet.Downward|RneFree.Neg.cor_dn._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|716ecea76719a220296b32c13a07e406
RneFreeAlphabet.Downward|RneFree.Neg.cor_dn._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|172aaf856687aec66470de5b8e3a03f4
RneFreeAlphabet.Downward|RneFree.Neg.cor_dn|theorem|semireducible|[]|propext+Quot.sound|994fdd0b8b6bf7b075e4de5a1eca3e1d
RneFreeAlphabet.Downward|RneFree.Neg.cor_even._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|fe7a6cd236ff08271bc4f748cdf3733f
RneFreeAlphabet.Downward|RneFree.Neg.cor_even._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|f11a8f1b6ed2168c797f2f936a62ecb1
RneFreeAlphabet.Downward|RneFree.Neg.cor_even|theorem|semireducible|[]|propext+Quot.sound|a691095dcac2b51f283ef406d8ac11b6
RneFreeAlphabet.Downward|RneFree.Neg.cor_le._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|9690be0d3c738bc72a6a30b2cfd35453
RneFreeAlphabet.Downward|RneFree.Neg.cor_le._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|d251af1dac117327a4363985e44113b9
RneFreeAlphabet.Downward|RneFree.Neg.cor_le|theorem|semireducible|[]|propext+Quot.sound|5a48789265e9edf9d2d6ee180955bc53
RneFreeAlphabet.Downward|RneFree.Neg.cor_low._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|9a3045c6c2addce8f9bed6753f9299f0
RneFreeAlphabet.Downward|RneFree.Neg.cor_low|theorem|semireducible|[]|propext+Quot.sound|cc35500f241342eac7ac5f6020ba078a
RneFreeAlphabet.Downward|RneFree.Neg.cor_one._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|d1f98d385f3974d1aca3d2fa375928b5
RneFreeAlphabet.Downward|RneFree.Neg.cor_one._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|2e7466810e7cf14be3bdf831f64eeda1
RneFreeAlphabet.Downward|RneFree.Neg.cor_one._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|c459eccf666a12adcb5dd9e00b708908
RneFreeAlphabet.Downward|RneFree.Neg.cor_one|theorem|semireducible|[]|propext+Quot.sound|ab72fecd72575f2c1214c3ac8e5f2cd5
RneFreeAlphabet.Downward|RneFree.Neg.cor_pw._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|3dd96e72574f171ed6d0a42d4d496d78
RneFreeAlphabet.Downward|RneFree.Neg.cor_pw._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|5e577301bff29ee48d512425ddfc2954
RneFreeAlphabet.Downward|RneFree.Neg.cor_pw._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|ec6ab52d06dcd3f65a1885c8d8f4999e
RneFreeAlphabet.Downward|RneFree.Neg.cor_pw|theorem|semireducible|[]|propext+Quot.sound|70f690fe5ee069e1823ce3981c97a692
RneFreeAlphabet.Downward|RneFree.Neg.cor_three._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|610090caf6fdd9c35f468b8c351d7b36
RneFreeAlphabet.Downward|RneFree.Neg.cor_three._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|0629cc9e06e57429978d31cfc3022c31
RneFreeAlphabet.Downward|RneFree.Neg.cor_three._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|a0072dc148d026dfaee06f4f5e7be092
RneFreeAlphabet.Downward|RneFree.Neg.cor_three|theorem|semireducible|[]|propext+Quot.sound|2c9e9546bfb74fa7bdddf12834bdd069
RneFreeAlphabet.Downward|RneFree.Neg.cor_up._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|040531abc8cde501f48dd8577a4e9436
RneFreeAlphabet.Downward|RneFree.Neg.cor_up._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|9843bd1413cfeefe9e997c41ff93f499
RneFreeAlphabet.Downward|RneFree.Neg.cor_up|theorem|semireducible|[]|propext+Quot.sound|d0b979387d298e65c0a065db7a4e922d
RneFreeAlphabet.Downward|RneFree.Neg.cor|def:regular14:safe|semireducible|[]|none|ad44bf1fe573b68ba088e3221904f500
RneFreeAlphabet.Downward|RneFree.Neg.len_pw._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|2057abd059b80a7133ef1616231f07c2
RneFreeAlphabet.Downward|RneFree.Neg.len_pw._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|88d2d7999f1ff7156309400a982c1563
RneFreeAlphabet.Downward|RneFree.Neg.len_pw|theorem|semireducible|[]|propext+Quot.sound|17d5bf62b4df5e4048f7062616bf70d1
RneFreeAlphabet.Downward|RneFree.Neg.nrun._f|def:abbrev:safe|reducible|[]|none|4c981aba7d375415665e35b3751e69a3
RneFreeAlphabet.Downward|RneFree.Neg.nrun._sunfold|def:regular14:safe|semireducible|[]|none|16c902a37554b0d8d8dc55d1e11afe45
RneFreeAlphabet.Downward|RneFree.Neg.nrun._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|d9ea50eb4cb303ac1fa2a359fdb17cf2
RneFreeAlphabet.Downward|RneFree.Neg.nrun.eq_1|theorem|semireducible|[]|none|14f56abe1c0772e48031ae556130e5b2
RneFreeAlphabet.Downward|RneFree.Neg.nrun.eq_2|theorem|semireducible|[]|none|8575fae79c3632516cc16e6ceb9a43df
RneFreeAlphabet.Downward|RneFree.Neg.nrun.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|7e721129d0b9452a27c9980851e4e621
RneFreeAlphabet.Downward|RneFree.Neg.nrun_low._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|49053d8dd429245ea3c07935f02632a5
RneFreeAlphabet.Downward|RneFree.Neg.nrun_low._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|9959dd2b19293011c22571d21981e4de
RneFreeAlphabet.Downward|RneFree.Neg.nrun_low._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|6627079a1735f6b08c253575c769bccc
RneFreeAlphabet.Downward|RneFree.Neg.nrun_low|theorem|semireducible|[]|propext+Quot.sound|a3e31f95555a30d887873f753e9a0b92
RneFreeAlphabet.Downward|RneFree.Neg.nrun|def:regular13:safe|semireducible|[]|none|165355a85ff5d2cbd951e67ef2da980a
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|ad4bc377780b9e9e229e89a820a3a9dc
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|fce4d908291b88aa21ec26f056c9ac02
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|fc4e402154d83e57ecbf296657fe6ae3
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|58ba21c66a23d89f793da2a7f3ba20ca
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|48a9c1a65308fb0f1aba0039072db110
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|54e16781b1273b6f73fed839b7440946
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|bec175dd177a410690ccdad8eefb8459
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|b9a162bca82fc3d06c93745295195559
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|bb840fc6de0c49815bb7a841480ccb23
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|811b8ef02fe79219f28993a5dc042d19
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|33cac745374c33faa90504b5bf6262c6
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|f767c2b3f1579b50ea3c676f44087ae3
RneFreeAlphabet.Downward|RneFree.Neg.ph_tail|theorem|semireducible|[]|propext+Quot.sound|9401bdf56bdc860ba8810f56d49dd4df
RneFreeAlphabet.Downward|RneFree.Neg.pw._f|def:abbrev:safe|reducible|[]|none|59f1402dd8712e71868ebf02fd987122
RneFreeAlphabet.Downward|RneFree.Neg.pw._sunfold|def:regular3:safe|semireducible|[]|none|91edbbbe8463478b31dfe4e1ba62f704
RneFreeAlphabet.Downward|RneFree.Neg.pw._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|1080a080a50a06d7daad680542697a04
RneFreeAlphabet.Downward|RneFree.Neg.pw.eq_1|theorem|semireducible|[]|none|5538fd96ad8449469400869e8a761564
RneFreeAlphabet.Downward|RneFree.Neg.pw.eq_2|theorem|semireducible|[]|none|0e1c4adc6231677777b6ac5a25505098
RneFreeAlphabet.Downward|RneFree.Neg.pw.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|8ea385a49cb0b84cd5f9eaaa21d69539
RneFreeAlphabet.Downward|RneFree.Neg.pw|def:regular2:safe|semireducible|[]|none|8c1e3274134c0db21680fa8dae9287a5
RneFreeAlphabet.Downward|RneFree.Neg.split._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4c85faba971256fc22fe3d1846738b82
RneFreeAlphabet.Downward|RneFree.Neg.split|theorem|semireducible|[]|propext+Quot.sound|d53ce1b9b2f694c0149e04f081bc94c9
RneFreeAlphabet.Downward|RneFree.Neg.tot_pw._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|cc7ef0d3b9ee72f40276a450414f9235
RneFreeAlphabet.Downward|RneFree.Neg.tot_pw._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b346f0641ac682af28af5a0ad84a021a
RneFreeAlphabet.Downward|RneFree.Neg.tot_pw|theorem|semireducible|[]|propext+Quot.sound|da3052e32461374e2d7597f28775f4cc
RneFreeAlphabet.Downward|RneFree.Neg.zero_before._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c3a7046f6ed8bdb9746dd4cc4a661831
RneFreeAlphabet.Downward|RneFree.Neg.zero_before|theorem|semireducible|[]|propext+Quot.sound|0dde9ddb9c6f6f54d9ba0508813a3eb6
RneFreeAlphabet.Fiber|RneFree.Double.Has.none|theorem|semireducible|[]|none|06b9bc2582b75450637fd5ac9cf9dd04
RneFreeAlphabet.Fiber|RneFree.Double.Has.single|theorem|semireducible|[]|propext+Quot.sound|1d313eccceaca2cf8767a7a9b919f965
RneFreeAlphabet.Fiber|RneFree.Double.Sp|def:regular12:safe|semireducible|[]|none|54f0d7141977b320ff98e3b64d8f0c2d
RneFreeAlphabet.Fiber|RneFree.Double.ch._f|def:abbrev:safe|reducible|[]|none|5def581dbf84c7f521328b93c1a588f9
RneFreeAlphabet.Fiber|RneFree.Double.ch._sunfold|def:regular4:safe|semireducible|[]|none|ded2153bb11772bb5c3820c701200b7d
RneFreeAlphabet.Fiber|RneFree.Double.ch._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|da1450b2e657ef77a20f01c75aba56d5
RneFreeAlphabet.Fiber|RneFree.Double.ch.eq_1|theorem|semireducible|[]|none|7b75cb7d2392597ba8aaf7ad5b0f6280
RneFreeAlphabet.Fiber|RneFree.Double.ch.eq_2|theorem|semireducible|[]|none|838d1a34851a5e26dee8988fa4f63d8f
RneFreeAlphabet.Fiber|RneFree.Double.ch.eq_3|theorem|semireducible|[]|none|45db4fd1ad8a9f21b94adfc951d47b80
RneFreeAlphabet.Fiber|RneFree.Double.ch.eq_def|theorem|semireducible|[]|none|fdf7df7e4d8d3c8b38bd34d1b15ed52d
RneFreeAlphabet.Fiber|RneFree.Double.ch.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|3ae22539f69ff34f7400c5e97d43e24c
RneFreeAlphabet.Fiber|RneFree.Double.ch_zero|theorem|semireducible|[]|none|7b75cb7d2392597ba8aaf7ad5b0f6280
RneFreeAlphabet.Fiber|RneFree.Double.ch|def:regular3:safe|semireducible|[]|none|7fe49e0ec772a8d266455f8956792a32
RneFreeAlphabet.Fiber|RneFree.Double.class_size._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8ee97fc29a374f9b32667b029f3d3bb9
RneFreeAlphabet.Fiber|RneFree.Double.class_size._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|edb39c5596fe19ef8e036e73037b3dd1
RneFreeAlphabet.Fiber|RneFree.Double.class_size|theorem|semireducible|[]|propext+Quot.sound|228b0c07750f6f795e3dd85d6b0e7482
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|eb57f233c5695dd142fbbc0748a614a6
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|70544b525d7f0ff08086d9a48d29314c
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|bcc6f1b033502da987523a84cda7e29f
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|38517d15248d6ae8cae70593e5fdfd1d
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|29a4fcb7f61ed1f34e78cd760ce277de
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|3e4781c88ec06355984ce08c37714377
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|7a4eb753bf90f6facc74fd115e00fa60
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|6154ab190e8d8839b643000bec24094c
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|9ec44258efedaf10dd5af0271b67da23
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|4d7c3e9803bb435456e778cec5ad6dcf
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|99b6b6a8e7c304f56850b358dc79196a
RneFreeAlphabet.Fiber|RneFree.Double.fiber._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|e972c3229af8b822844596b918763637
RneFreeAlphabet.Fiber|RneFree.Double.fiber|theorem|semireducible|[]|propext+Quot.sound|c670405376e7bc5e9757e6a02ec74848
RneFreeAlphabet.Fiber|RneFree.Double.keep._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|bbb2d8282a904b4b01854759885305c5
RneFreeAlphabet.Fiber|RneFree.Double.keep._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|7ed26506a8e2e2062360340b13e8ef5d
RneFreeAlphabet.Fiber|RneFree.Double.keep|theorem|semireducible|[]|propext+Quot.sound|05301bdaefeaf97a62542699645d1f9f
RneFreeAlphabet.Fiber|RneFree.Double.ones._f|def:abbrev:safe|reducible|[]|none|d72f404315b9187f9c83ce799ef7745e
RneFreeAlphabet.Fiber|RneFree.Double.ones._sunfold|def:regular3:safe|semireducible|[]|none|ca4288ff557bd8ff45a58cb1dc487520
RneFreeAlphabet.Fiber|RneFree.Double.ones._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|e5f4f77729cd39db7d7296b9561f7b6f
RneFreeAlphabet.Fiber|RneFree.Double.ones.eq_1|theorem|semireducible|[]|none|d4fb446e686727ddfa602f5f78c8bd6e
RneFreeAlphabet.Fiber|RneFree.Double.ones.eq_2|theorem|semireducible|[]|none|8bff00d3648980e97e572eccfd1fc0ec
RneFreeAlphabet.Fiber|RneFree.Double.ones.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|e39b4a7bf09238c50a2443bf550a4062
RneFreeAlphabet.Fiber|RneFree.Double.ones|def:regular2:safe|semireducible|[]|none|a30727a56ba0ea7fcd8d7672b6eb60f4
RneFreeAlphabet.Fiber|RneFree.Double.peak32._proof_1_1|theorem|semireducible|[]|none|111d4482c89ed893f3f0a1e0677a6cc8
RneFreeAlphabet.Fiber|RneFree.Double.peak32|theorem|semireducible|[]|none|111d4482c89ed893f3f0a1e0677a6cc8
RneFreeAlphabet.Fiber|RneFree.Double.peak_bound._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c1b39ee59f9176e9974cf10495421e35
RneFreeAlphabet.Fiber|RneFree.Double.peak_bound._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|fd7553b3c8963f458675b1cebcb689f2
RneFreeAlphabet.Fiber|RneFree.Double.peak_bound._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|2233539a4bf018437c880475e5d8923c
RneFreeAlphabet.Fiber|RneFree.Double.peak_bound|theorem|semireducible|[]|propext+Quot.sound|52862ed750ab3004cf19a79b8ab1c5eb
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|93a70429cb44cae1a4fe5acca5e8d4b7
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|484ad44cc66887c5f5635ee718c84143
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|03fe9efcbdb6d4989dff0e9b6fc443ee
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|c6c911a770974206c9ff5a8f47386ec7
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|2d692957acb27ea48cbdd184f4c1310b
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|31209828d7236077b24dfa65ffeaea68
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|72afc7d0e6e3895d18b3b265d5151ef0
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|f60bbb6eff5e0b2d650409e34436ce58
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|1cef4e61593eb4802ff951fd7149ee55
RneFreeAlphabet.Fiber|RneFree.Double.peak_sharp|theorem|semireducible|[]|propext+Quot.sound|e54f54f30d46e9590ee98e244e43b0e0
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|eb57f233c5695dd142fbbc0748a614a6
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|1317a23c70cf2392f91c5551af4f85f2
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|c5f24018b35bbe4fa18efe1b2ca7d95c
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|e6a537b28b986c4313261e84f7391cce
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|2b3931e7e778bc1d464bd185d2e8937d
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|5d824b7112f09b746be1e100046aa448
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|f6d435e1cc8e538e899742188571d51f
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|7d261a6e47db5a922eb1e68e1c69a4b5
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|b10918cd4a47e86a66f46f3e27ab4067
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|7db1c4ebeed52d87403761a872b4783a
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|3932fe03cf91de4ed9da10026bf19b9b
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|2c60e597e27cc2954d1d3df04583e7f9
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|0ef1bceec5191510f7d33b9faebd4be5
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|6ee6fbd31168ce7ba1367cce2ac76b39
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|7a4eb753bf90f6facc74fd115e00fa60
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|500b3d08aefbb775d1bf27f50b8a8c24
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|c5058c432eb6cffd2e87c59b0bae5ffc
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|9ec44258efedaf10dd5af0271b67da23
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|b58d354a3f4c6c3be3ecfa28f25c9b16
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|6edd95ee92a788c85d95fe342e2340ba
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|2f603df0ef3b542e90ee0b8231d65ea7
RneFreeAlphabet.Fiber|RneFree.Double.room._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|60b13d24885375d302cdc9b98255ed6f
RneFreeAlphabet.Fiber|RneFree.Double.room|theorem|semireducible|[]|propext+Quot.sound|54485c30a8da00a1166b3705e75c9898
RneFreeAlphabet.Fiber|RneFree.Double.trip._f|def:abbrev:safe|reducible|[]|none|3e0f5befed62420864d85757a7c4ef53
RneFreeAlphabet.Fiber|RneFree.Double.trip._sunfold|def:regular5:safe|semireducible|[]|none|e1c458d00348ddd9601f91c344274ae4
RneFreeAlphabet.Fiber|RneFree.Double.trip._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|f7fa88ab64158d9e2eabc2fdc224aa10
RneFreeAlphabet.Fiber|RneFree.Double.trip.eq_1|theorem|semireducible|[]|none|3dfbd7015cef7dd8a89a83738d8bcdbf
RneFreeAlphabet.Fiber|RneFree.Double.trip.eq_2|theorem|semireducible|[]|none|1d3ec5015a72383e64f6b7bdf89a30c3
RneFreeAlphabet.Fiber|RneFree.Double.trip.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|645ba0543d9756b104cc44b0c162c7d1
RneFreeAlphabet.Fiber|RneFree.Double.trip|def:regular4:safe|semireducible|[]|none|ce0ba8fc2b4be1ec7cc6bb2fd38c68d5
RneFreeAlphabet.Fiber|_private.RneFreeAlphabet.Fiber.0.RneFree.Double.ch.match_1.eq_1|theorem|semireducible|[u_1]|none|4ffb83df6c94f663b921bef853d8795a
RneFreeAlphabet.Fiber|_private.RneFreeAlphabet.Fiber.0.RneFree.Double.ch.match_1.eq_2|theorem|semireducible|[u_1]|none|a68a743ceccca17b9df2c502cf443775
RneFreeAlphabet.Fiber|_private.RneFreeAlphabet.Fiber.0.RneFree.Double.ch.match_1.eq_3|theorem|semireducible|[u_1]|none|49d0b46a4056ad08cdaac95d460bdcc4
RneFreeAlphabet.Fiber|_private.RneFreeAlphabet.Fiber.0.RneFree.Double.ch.match_1.splitter|def:abbrev:safe|semireducible|[u_1]|none|f2a92f4105dc5abd9923923106195427
RneFreeAlphabet.Lengths|RneFree.Double.Spells|def:regular12:safe|semireducible|[]|none|b9d5561a83d6dba57a4e5509b03f20de
RneFreeAlphabet.Lengths|RneFree.Double.bonus.eq_1|theorem|semireducible|[]|none|7b2b55a81e5845b447fc3afd15245834
RneFreeAlphabet.Lengths|RneFree.Double.bonus|def:regular11:safe|semireducible|[]|none|927ed0358ddfed83c3e05431dffff985
RneFreeAlphabet.Lengths|RneFree.Double.bounds|theorem|semireducible|[]|propext+Quot.sound|532a61a31cf8b193bfeaa225a1e1455c
RneFreeAlphabet.Lengths|RneFree.Double.disjoint|theorem|semireducible|[]|propext|4af724df448228d4b458af40caf392cb
RneFreeAlphabet.Lengths|RneFree.Double.extend._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|b63bf37c8f00119b069cde3d43e4fdfb
RneFreeAlphabet.Lengths|RneFree.Double.extend._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|6ab437286d7451173be7a14c017beafd
RneFreeAlphabet.Lengths|RneFree.Double.extend._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|2748128713adf015aa0486717b545e98
RneFreeAlphabet.Lengths|RneFree.Double.extend._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|5c7518b56a5ab71ee88205ca4cb8dfaf
RneFreeAlphabet.Lengths|RneFree.Double.extend|theorem|semireducible|[]|propext+Quot.sound|24d95657a79dbb61904023b8d8cdfe25
RneFreeAlphabet.Lengths|RneFree.Double.image_iff._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e18f36bbbceec7da02297ec3cbde7435
RneFreeAlphabet.Lengths|RneFree.Double.image_iff._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|2e712507f78868fc69115b036bcea693
RneFreeAlphabet.Lengths|RneFree.Double.image_iff|theorem|semireducible|[]|propext+Quot.sound|265710360329157255a270ac66716353
RneFreeAlphabet.Lengths|RneFree.Double.slots._f|def:abbrev:safe|reducible|[]|none|eec018456d20f226b1d361429550181a
RneFreeAlphabet.Lengths|RneFree.Double.slots._sunfold|def:regular13:safe|semireducible|[]|none|59c5d1b458815c1b439beace36cc6463
RneFreeAlphabet.Lengths|RneFree.Double.slots._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|6f8d6bdc994ce3f1f2f7d03fa9572de5
RneFreeAlphabet.Lengths|RneFree.Double.slots.eq_1|theorem|semireducible|[]|none|97eef90d9d56a7cc39d124cf11768cb3
RneFreeAlphabet.Lengths|RneFree.Double.slots.eq_2|theorem|semireducible|[]|none|f0bedd8ba95f856ac32b78ad470145a9
RneFreeAlphabet.Lengths|RneFree.Double.slots.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|cc8f4a93c725aa72276ee689086bc615
RneFreeAlphabet.Lengths|RneFree.Double.slots|def:regular12:safe|semireducible|[]|none|184f809d42282b1aac5ee3236aa54db9
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|39275487d55cf8012fea22eebd34cdd7
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|76297c76f03eed58a745495675388c61
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|8aa2bcc54c34c0342efa3a3aa6a9c341
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|0e7526b1876340c17ec6f28c0e3126e4
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|76ba29d099567014ce78039b67471e1e
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|d0efa89b4c2c31f28df75863a8ea5155
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|50acd6556d140131448b44d725954a8f
RneFreeAlphabet.Lengths|RneFree.Double.spell._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|58bbfee93f0515b15c253d601840dfde
RneFreeAlphabet.Lengths|RneFree.Double.spell|theorem|semireducible|[]|propext+Quot.sound|00cd6be80b1b1f9d0fc907086a623d5a
RneFreeAlphabet.LocalLarge|RneFree.adv_per._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|5c81f21da13ec4758b721a261763afd4
RneFreeAlphabet.LocalLarge|RneFree.adv_per|theorem|semireducible|[]|propext+Quot.sound|bfce6c4db06d28187aaba521b9c6534f
RneFreeAlphabet.LocalLarge|RneFree.cut_at._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|b7674b8e45a72f4dfd397188995997fa
RneFreeAlphabet.LocalLarge|RneFree.cut_at._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|8ce22c506162a2372c0507a3b6f8eda9
RneFreeAlphabet.LocalLarge|RneFree.cut_at._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|255c1c6536cf8166612b7b320e1f0e02
RneFreeAlphabet.LocalLarge|RneFree.cut_at|theorem|semireducible|[]|propext+Quot.sound|7d9e69d2a95cbe7410438204acf215af
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|6f4653695ad07351e4411e8951a5faeb
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|206069a4cded80827ef962c19a130dc1
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|ad4b55afbdcb1504a2d2d6acc36b9d2a
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|f77d66d9dbd6b2678ee935a9ec34d16a
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|21fbcdd3fdfc4609381859671cab5463
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|21aa160bfef41622acb7893c82ff61b7
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|114c31134739aeeea80aced54f75978f
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|15d3aa0fa0bf4cf654b8bbc4d86252f5
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|d21eb65f12ad4bb52f40ab415c8ca7c9
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|230e1a5a502a2913aad4cbe1a3d7626d
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|645d2bc81c0c7f23ad5d43ee7924ba1f
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|1ddfc5c7df8ac141c955f44942ec7126
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|47797f4bea48f893cda791fd41c2957b
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|13a5d625823a70ebb5fe396f8ad8d312
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|88379115314ce6fcb5e2ea4b1184e4d4
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|c8891cadd2a49de4c21cdf9e9c72f6aa
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|d173dab674f94c27c01bbf6f3b2fbe90
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|894bbce485ec610b3030669ac7af9ce4
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|9395baceeabefd1b58abb531e52ede15
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|311fa2cf21911dc2de7524ae168d4787
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|4be3dd57bd809cd059732192fa4099d1
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|4dba8138ad839155a988551e87828da1
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|fdb71e576317cbd6b1f7c9906d227b3c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|8a801ce25218750b9e1bc4768f0d92a8
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|b2d857e5d17e02fd614bb6c45e0a5fe8
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|cd54997113b5df7fd78b4b55962f6a4d
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|a9b385b6d4880d456e6e55357e4c4553
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_35|theorem|semireducible|[]|propext+Quot.sound|dfd50d7d7448e9b7ef0d5b2590b32f76
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_36|theorem|semireducible|[]|propext+Quot.sound|cb43866541922de371979d24f3c400e6
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_37|theorem|semireducible|[]|propext+Quot.sound|66fe31ebcd9df55f53813749828aeb97
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_38|theorem|semireducible|[]|propext+Quot.sound|3b817d0faaee23871bb8d3a55df8fd9c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_39|theorem|semireducible|[]|propext+Quot.sound|5f0a19480d6e2a3c08d8ffbfa1d23683
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|099627503244282f5e5c08fd15d2a284
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_40|theorem|semireducible|[]|propext+Quot.sound|6944a6ba279a5c9d55916b197cda2d3a
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_41|theorem|semireducible|[]|propext+Quot.sound|8956da712401a0058126d14e8e9f54e0
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_42|theorem|semireducible|[]|propext+Quot.sound|805e3a900ed70b8f8619b2e32233e281
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_43|theorem|semireducible|[]|propext+Quot.sound|39c3aee254d242e648558c70cd3e4389
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_44|theorem|semireducible|[]|propext+Quot.sound|6a31814a116c7dc8354ec5ad8a704893
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_45|theorem|semireducible|[]|propext+Quot.sound|2fa006138807250b33291b1cd8aff95c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_46|theorem|semireducible|[]|propext+Quot.sound|d85f979c34ca35047e3e88962baf1a01
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_47|theorem|semireducible|[]|propext+Quot.sound|43d27b87a9eb825539610cdc2ee25fee
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_48|theorem|semireducible|[]|propext+Quot.sound|ccc6917ad1e20f9e22b24e60c789b999
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_49|theorem|semireducible|[]|propext+Quot.sound|f92081ed55eede3486646e415ede91e9
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|130abf904f4ec337161a8924bd462f5c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_50|theorem|semireducible|[]|propext+Quot.sound|5b2e4199fb0b28d3e82145e6a7dc7680
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_51|theorem|semireducible|[]|propext+Quot.sound|bec4b796cbedc2d86eefe6b24a4cb8e9
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_52|theorem|semireducible|[]|propext+Quot.sound|e890dc403886c148ff269a77f1946e8d
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_53|theorem|semireducible|[]|propext+Quot.sound|39adc18157f98e4260d109c1b5ba4d8a
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_54|theorem|semireducible|[]|propext+Quot.sound|66319e60ec903629e8951e861a790ab6
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_55|theorem|semireducible|[]|propext+Quot.sound|e28fc29695a9c91d8ec29ddc48bb0a75
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_56|theorem|semireducible|[]|propext+Quot.sound|b3d2752d06c6d4e182a53aaaac5e5101
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_57|theorem|semireducible|[]|propext+Quot.sound|3e0f5d79cc76869f31e46bb0ee3f613d
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_58|theorem|semireducible|[]|propext+Quot.sound|a860930ebdf22324080c49322dc3d225
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_59|theorem|semireducible|[]|propext+Quot.sound|b1de5d5f469c56e3e1e3969e35e2de6b
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|3e75ba7548524dfd61fbd7a7593d4f9c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_60|theorem|semireducible|[]|propext+Quot.sound|d5cbb15c9ee7eeea9df23f75d05a885a
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_61|theorem|semireducible|[]|propext+Quot.sound|aacb9b36dbc8037d84479c7bcd97f88f
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_62|theorem|semireducible|[]|propext+Quot.sound|ddb8466120f2d37d6f9e7d11a2731b50
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_63|theorem|semireducible|[]|propext+Quot.sound|118f21a83ce039ae88bed406885f3a87
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_64|theorem|semireducible|[]|propext+Quot.sound|07e21b1a8002394ea84c9f4823a67f66
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_65|theorem|semireducible|[]|propext+Quot.sound|14a7744ff082bc72ff0657ef5eb6acfe
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_66|theorem|semireducible|[]|propext+Quot.sound|cdf25658052eb548f5e18c0b196958d3
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_67|theorem|semireducible|[]|propext+Quot.sound|44cef6412286db9ea58f55c6cddba094
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_68|theorem|semireducible|[]|propext+Quot.sound|6981af9f869585df60214e675f79f9e0
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_69|theorem|semireducible|[]|propext+Quot.sound|601e377ca5329e1943f8a14f21bd9235
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|36830dd82c906a79e0003138767fcf41
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_70|theorem|semireducible|[]|propext+Quot.sound|9bceb465111c9e067f9badbceea9c76c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_71|theorem|semireducible|[]|propext+Quot.sound|999db43d2b8f2c8701a0de996579564f
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_72|theorem|semireducible|[]|propext+Quot.sound|b2b47742958005106139d3879b13f98f
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_73|theorem|semireducible|[]|propext+Quot.sound|96cf914429e132accc333aa1f4fa93e4
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_74|theorem|semireducible|[]|propext+Quot.sound|f93100649312b85244b0ca98a77d4ef4
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_75|theorem|semireducible|[]|propext+Quot.sound|1cb7d8a8288700c3f93c421b30df212d
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_76|theorem|semireducible|[]|propext+Quot.sound|2c43c78ff6fd343ba9c839bb2baa7516
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_77|theorem|semireducible|[]|propext+Quot.sound|0cc1b5d2961207d442b865d0e5717f1f
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_78|theorem|semireducible|[]|propext+Quot.sound|bcb4de610896b742653863234e9a25c0
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_79|theorem|semireducible|[]|propext+Quot.sound|47adf335ad174ed13ab57b485512d306
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|048cf93b0f4c24df6e119b7fe73e91b7
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_80|theorem|semireducible|[]|propext+Quot.sound|84ff8e463f9bac8904343f16b46fe06d
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_81|theorem|semireducible|[]|propext+Quot.sound|c801c0a72af2fca5761462ec1a9eb7e8
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_82|theorem|semireducible|[]|propext+Quot.sound|4d880dd76c2be2c7e7b64d7ad7d39cca
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_83|theorem|semireducible|[]|propext+Quot.sound|dec6b1aaaddfabd69ed135ec83e99abd
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_84|theorem|semireducible|[]|propext+Quot.sound|f21da349eb78751a81efa04f16403a51
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_85|theorem|semireducible|[]|propext+Quot.sound|4f8a3bd8a5cadc62fb29bc04f1072b12
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_86|theorem|semireducible|[]|propext+Quot.sound|472235c3760c73a4f173f4c9941847ae
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_87|theorem|semireducible|[]|propext+Quot.sound|52c5de7fc8b2d008eb0176079c4b7032
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_88|theorem|semireducible|[]|propext+Quot.sound|eee6f4f9d7a65a11e442ad37605f2c71
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_89|theorem|semireducible|[]|propext+Quot.sound|8cfafa9298cdc3f5e11dc520291af72c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|85dd609a80088a0b23bdb933ffc47b4b
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_90|theorem|semireducible|[]|propext+Quot.sound|014841a0975586f5b18190d678204c5c
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_91|theorem|semireducible|[]|propext+Quot.sound|e48fe8354df2e9cbe4fe3700e01374b2
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_92|theorem|semireducible|[]|propext+Quot.sound|e336081bc632fb88287996fb54a406e4
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_93|theorem|semireducible|[]|propext+Quot.sound|70c16b2bd556f9103c6dfdfbb249ffa7
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_94|theorem|semireducible|[]|propext+Quot.sound|fa61147828a0e3c15278e064fc7e2e7a
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_95|theorem|semireducible|[]|propext+Quot.sound|e82941769e3976ba3beb3a9dba43a018
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_96|theorem|semireducible|[]|propext+Quot.sound|04d024fbe63d4c2e9a308c5b4bcb9129
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_97|theorem|semireducible|[]|propext+Quot.sound|6655497cb2640053b04e177b93dd3f55
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_98|theorem|semireducible|[]|propext+Quot.sound|a4f206b172feb05f502d6fc32b4caa43
RneFreeAlphabet.LocalLarge|RneFree.loc3._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|87211a0addd3806209baaf3ca5e425c5
RneFreeAlphabet.LocalLarge|RneFree.loc3|theorem|semireducible|[]|propext+Quot.sound|39c3e8d2129e38259aefe53d1dd53f7f
RneFreeAlphabet.LocalLarge|RneFree.orb_per._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|5c81f21da13ec4758b721a261763afd4
RneFreeAlphabet.LocalLarge|RneFree.orb_per._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|4c8784045bb0d8bf318c048988898d86
RneFreeAlphabet.LocalLarge|RneFree.orb_per._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|99c4b6c4ca1a8dedde196a469a312426
RneFreeAlphabet.LocalLarge|RneFree.orb_per|theorem|semireducible|[]|propext+Quot.sound|073167a5152981aa8440a0f632d4c622
RneFreeAlphabet.LocalLarge|RneFree.pv_ne|theorem|semireducible|[]|none|6d3a248f605c87cf662784a028bd4df8
RneFreeAlphabet.LocalLarge|RneFree.split3._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|18c64bca8bbae3ef7c0196c320d8c266
RneFreeAlphabet.LocalLarge|RneFree.split3._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|f879ca095372dd9c328c1cc48d751b88
RneFreeAlphabet.LocalLarge|RneFree.split3._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|3ec0cbb461d0fb97a7b43f98fa396eb6
RneFreeAlphabet.LocalLarge|RneFree.split3._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|570bbc9e72a09bb39bd57bd7ff4c8048
RneFreeAlphabet.LocalLarge|RneFree.split3._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|62c600293989d32c25834a33333bcc02
RneFreeAlphabet.LocalLarge|RneFree.split3|theorem|semireducible|[]|propext+Quot.sound|963ab8742ed409822071b05c39406ed8
RneFreeAlphabet.LocalSmall|RneFree.ex_class1|theorem|semireducible|[]|propext|559c3402d84d465d9e91be1631816fab
RneFreeAlphabet.LocalSmall|RneFree.ex_class2|theorem|semireducible|[]|propext|4b0ed0216107ff1f095a27836e9beda9
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|7eda5582abf33a3f6313e9f5434e8c42
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|50215999ceebe76a287276c0c3ff7d32
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|826679e587781d699166c231b49125ff
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|eae46188383b702ff5ccc5c68f4ba6a3
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|ff1866897e389de57bb889a3b2a70e3a
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|5a7b5373db9a30f26eefd75de29d833a
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|59cb3c24a1f06bfacbb7f03424e3b631
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|ffbbcd7151831463f5520259e623e2b6
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|012dcb48215607f7a90556aca0518de1
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|1e9d1f1a1de0318aa7d4d2f629fd30af
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|66d099224266faccf7fcf6a29dbedec4
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|03e777060c5b2fe337c579adb92581f0
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|bc8a15db44424a67c18c51e68e1aefd7
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|edc021d07e16fabd4c00e5bdae88ce0f
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|ec6a8b898adc53bc7b6e443508b59926
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|285590b39dcdd49eb1aa420609d3c5ab
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|7ed84299fe762bb13a7d975e958b8b45
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|dd473e51c324c994f2fb944664cf39ea
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|24dc9f00527e135bac98a66e85b1e0f8
RneFreeAlphabet.LocalSmall|RneFree.loc1._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|efcb4a8cbc8ebda5f400654fedb9d2bc
RneFreeAlphabet.LocalSmall|RneFree.loc1._simp_1_3|theorem|semireducible|[u_1]|propext|10287398b532096f30746e1f3702620d
RneFreeAlphabet.LocalSmall|RneFree.loc1._simp_1_4|theorem|semireducible|[u_1]|propext|719f1747625c9168ab3549e1450b9a60
RneFreeAlphabet.LocalSmall|RneFree.loc1.match_1_1|def:abbrev:safe|instanceReducible|[]|none|ae10de8d9c3a20476c562aaae53acdae
RneFreeAlphabet.LocalSmall|RneFree.loc1|theorem|semireducible|[]|propext+Quot.sound|ac8fb7bbc6b7a2094621c07381162739
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|5ed139eb710412effa05749fe3de14e7
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|0305f50faffedbe9a98a0cb9d9e9d488
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|e6afedcfabf0461a22aa4bd537d49e5b
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|b7bb622b6dc831bfbc6c6f3a1a21016c
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|e59b2f387428ac240b1754185b64bfd8
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|311fa2cf21911dc2de7524ae168d4787
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|8edf5f88614a0fa594aeb68a932ded6c
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|07d82919b9d98a7769b3ea0c49a6b418
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|178763371e219439b21c061d5539fb24
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|c3dbb9796db4e8d216d87357ec8711d0
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|a2097495ca56e4661199d311bbcc9e1d
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|6d9900c627015ccee2e968cc86f051dc
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|22611c98a9d8a537a5c0270ec55af39e
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|d60c0484e36d5c5ea2daafce522962c2
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|a6197866955367a401d36d78d3dbead8
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|5185f1626587351badca3441316d2c7a
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|21fbcdd3fdfc4609381859671cab5463
RneFreeAlphabet.LocalSmall|RneFree.loc2._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|15d3aa0fa0bf4cf654b8bbc4d86252f5
RneFreeAlphabet.LocalSmall|RneFree.loc2._simp_1_1|theorem|semireducible|[u_1]|propext|10287398b532096f30746e1f3702620d
RneFreeAlphabet.LocalSmall|RneFree.loc2._simp_1_2|theorem|semireducible|[u_1]|propext|719f1747625c9168ab3549e1450b9a60
RneFreeAlphabet.LocalSmall|RneFree.loc2|theorem|semireducible|[]|propext+Quot.sound|c025372e10d47ab02e23d11d38e2df13
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_100|theorem|semireducible|[]|propext+Quot.sound|7a8a0a4a62337ee3c9928b295a270088
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_101|theorem|semireducible|[]|propext+Quot.sound|664b6075146f270c54d8b2ccc6077ad4
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_102|theorem|semireducible|[]|propext+Quot.sound|ac97b5c43a9e9283bc02b05b4f54edb6
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_103|theorem|semireducible|[]|propext+Quot.sound|58c2adbe2408b3cfb60063030ba8c5b6
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_104|theorem|semireducible|[]|propext+Quot.sound|e23a1a90dfee4791b66f8f6bc8f1b0f0
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_105|theorem|semireducible|[]|propext+Quot.sound|f9e3fbf239f49e020d5201b595e4cd68
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_106|theorem|semireducible|[]|propext+Quot.sound|d1ba2b133bbbb627dc7981c6cd4e3c99
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_107|theorem|semireducible|[]|propext+Quot.sound|0079e22fcd76d4fcd6ca109dde6fb10c
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_108|theorem|semireducible|[]|propext+Quot.sound|e3cf514e035a3c1368d773eaa62d05be
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_109|theorem|semireducible|[]|propext+Quot.sound|d3fbba8308dceb226d35809249487a5e
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|2ebfe9e0128a51bb7e724b9770a1b908
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_110|theorem|semireducible|[]|propext+Quot.sound|025695232a21bf9d74b7dbd84df569d0
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_111|theorem|semireducible|[]|propext+Quot.sound|0bb41ef0537dddd2288563079d06296a
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|03c11d258354a947719b13d058ad3ee7
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|aab1dc89810a48b2d682dde9780c38cd
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|a33562e5b9c50a2561f9632dc26998b7
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|25d7111f2aefa682e60b0f87925fff22
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|c6517294305671b7d2be1617a1013b50
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|9d0f0dda7af4e0b98cf71c5d1d8be10c
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|16a2db5a3ba533170f8ba6167cba2067
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|4f1652532e19e2295f96d7bbed6ffc94
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|49d9170a34f07de19d3806bd35f8d741
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|67a40f96af8ebf657fdad7586ea0ca52
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|fd9030a9e5886e87200b42d4e6f46aff
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|9394a48fb44a6e201b434db72054feaf
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|503b2dafe827d465bd8a70ac65d5272f
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|8f5680ed1d4ea79b0c0fea971637eca7
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|f58d989a0800ed399cfd1569a5da8cc9
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|45cd74b1bd0104d292c90b3574cca4ce
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|674c2e75b73c436dedaae1771a267a39
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|5e32215fa920255ec08e3551c7f7a2a8
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|7a502ea75321ff8c4b8a8ab90b00afb5
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|60adb78582c73a1ca87f1903bc14fc85
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|1198d1583bae9e70cab6d961e373850d
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|2a68150611581b781165736cf01fbfd4
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|debfd713055240350ac3a3d602efbe27
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|3838e61233d6e0e3a541da9aa1195c05
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_35|theorem|semireducible|[]|propext+Quot.sound|a552ac024e965f8b8a295c5f55f103a8
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_36|theorem|semireducible|[]|propext+Quot.sound|2c27cfb0380caf868f63f9f3647217aa
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_37|theorem|semireducible|[]|propext+Quot.sound|99c3506376c498d2aad2e170a01a8f37
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_38|theorem|semireducible|[]|propext+Quot.sound|0d73a3d35f0d69b26c4f3396903be8ae
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_39|theorem|semireducible|[]|propext+Quot.sound|4c6b0b3525e24b176987981ad23728ea
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|9e3e54edc503af19eb3ee015e5e562ee
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_40|theorem|semireducible|[]|propext+Quot.sound|d0f059e4cf2daab0792038e06b035963
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_41|theorem|semireducible|[]|propext+Quot.sound|a1b1edd0bd7b9e609ca3399c1a9c42ff
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_42|theorem|semireducible|[]|propext+Quot.sound|fbe805abb56cb21aca5ff3a3670cb2a7
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_43|theorem|semireducible|[]|propext+Quot.sound|3a83965e50552c6e80f9839c3a4ebc3e
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_44|theorem|semireducible|[]|propext+Quot.sound|19ff47bd15b5a3cd9408b98cb445c192
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_45|theorem|semireducible|[]|propext+Quot.sound|a15be3641dc33196800e0a68e6ffb123
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_46|theorem|semireducible|[]|propext+Quot.sound|969b8df0b4fef09482f1d9beba1d81ed
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_47|theorem|semireducible|[]|propext+Quot.sound|f0f842b465b4d99231776f288f40d026
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_48|theorem|semireducible|[]|propext+Quot.sound|17bb01c72f020b5401d30e294018c8ff
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_49|theorem|semireducible|[]|propext+Quot.sound|684b993024fb3c6306e496a1b2da4fc8
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|78b94abf4eb6e0441fe820926f01cffe
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_50|theorem|semireducible|[]|propext+Quot.sound|c5c102f56ef58c6f09ebc414af10247c
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_51|theorem|semireducible|[]|propext+Quot.sound|2455bff13adfbd216913c6379308244d
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_52|theorem|semireducible|[]|propext+Quot.sound|60ac8cb3f6ec9465c55aabfbe6cf68c8
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_53|theorem|semireducible|[]|propext+Quot.sound|0777cf7779baa275007dc76015b07800
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_54|theorem|semireducible|[]|propext+Quot.sound|32f8c66941b4ebd2ebc23a73a3c64bfc
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_55|theorem|semireducible|[]|propext+Quot.sound|b53aa10c4b58e7c27b0f5461422418ed
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_56|theorem|semireducible|[]|propext+Quot.sound|b36d888e30cf2bd7fd2434a4f08b223e
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_57|theorem|semireducible|[]|propext+Quot.sound|fd0125f448d934d4b406d79d217acf3d
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_58|theorem|semireducible|[]|propext+Quot.sound|65980d30bcbff61d4b1a93434c5ec93e
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_59|theorem|semireducible|[]|propext+Quot.sound|dd41d3e0d9839a46f3c01c97c7845869
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|198d76413e5e162401cb35e1c3dab893
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_60|theorem|semireducible|[]|propext+Quot.sound|ccd4394ae208b8cbc7e8f819ff9dfc04
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_61|theorem|semireducible|[]|propext+Quot.sound|1061ad30a8b5e867767d6ff948dbe837
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_62|theorem|semireducible|[]|propext+Quot.sound|e7a4231258d9b82f6a88ce19af9779ba
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_63|theorem|semireducible|[]|propext+Quot.sound|3775711dc9f5bbdfa4d2255138fc128e
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_64|theorem|semireducible|[]|propext+Quot.sound|ad4933f7e10d2dfad4ade458975396d4
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_65|theorem|semireducible|[]|propext+Quot.sound|caa990feee73b0b3ade301dcb6729890
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_66|theorem|semireducible|[]|propext+Quot.sound|fdd4f9bd4fbb00e6f536a2ad98627ce2
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_67|theorem|semireducible|[]|propext+Quot.sound|9e6fbe005ff109f25cdf1da21dd97c73
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_68|theorem|semireducible|[]|propext+Quot.sound|256c51df455aea2f07bab6420fba2fb5
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_69|theorem|semireducible|[]|propext+Quot.sound|3f500098318d45be45e7204080b2d3d2
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|627b46edaa082a024338aaad78dcc493
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_70|theorem|semireducible|[]|propext+Quot.sound|ed357c99c48980c9a4d2e598f14da0b5
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_71|theorem|semireducible|[]|propext+Quot.sound|2d52750381058b425beff9bda962e4b2
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_72|theorem|semireducible|[]|propext+Quot.sound|af0b05668692e23694f1374564c3321f
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_73|theorem|semireducible|[]|propext+Quot.sound|c0b04639fbb62de3fca4d568fb39e75b
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_74|theorem|semireducible|[]|propext+Quot.sound|46e0a4598e100365870d6c02557136f8
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_75|theorem|semireducible|[]|propext+Quot.sound|fd22d72b58a319114ea01e1904cba741
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_76|theorem|semireducible|[]|propext+Quot.sound|63747b66fd1bb0f822034e17a8f7b229
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_77|theorem|semireducible|[]|propext+Quot.sound|80ef17803ed4064a0d3016d0ccdec682
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_78|theorem|semireducible|[]|propext+Quot.sound|8b3a7b95be638ef342e6d04a7974eb20
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_79|theorem|semireducible|[]|propext+Quot.sound|71f3449771be65584839a253c95998a4
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|b1d6a8bb391acb35228d46038fe8d4c1
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_80|theorem|semireducible|[]|propext+Quot.sound|91ace93ff17b6dd7a8f7bbdd5e1a8793
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_81|theorem|semireducible|[]|propext+Quot.sound|689a64753643794475ba934c2393a933
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_82|theorem|semireducible|[]|propext+Quot.sound|3b9319a5910707ab75bec33952f4809d
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_83|theorem|semireducible|[]|propext+Quot.sound|5fa6a91b1930d47c3fc4379d2e309ab9
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_84|theorem|semireducible|[]|propext+Quot.sound|398efaa70240e7facb42123f63588a03
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_85|theorem|semireducible|[]|propext+Quot.sound|25b3e746959c22e9bdb512784537eb4e
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_86|theorem|semireducible|[]|propext+Quot.sound|52f0ca72345d5d60680997a0f8d07f32
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_87|theorem|semireducible|[]|propext+Quot.sound|619de9cca3fc467b3813926f71a1453a
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_88|theorem|semireducible|[]|propext+Quot.sound|356418237c927f337190597bdfbc69cf
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_89|theorem|semireducible|[]|propext+Quot.sound|8c9af930f787587d33537f2adc78cc61
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|0522914630aba22abff2dc569b207c60
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_90|theorem|semireducible|[]|propext+Quot.sound|33c6de45a7e530546dc1dbd72f158140
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_91|theorem|semireducible|[]|propext+Quot.sound|cd20671ed300c56f30cbb34d1d71d253
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_92|theorem|semireducible|[]|propext+Quot.sound|19c28dd16901ca02025fb36f6e71d734
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_93|theorem|semireducible|[]|propext+Quot.sound|ce400b995ac6e1e4e5e225143a617a4a
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_94|theorem|semireducible|[]|propext+Quot.sound|e90008533b6c4a4d3a2fd12dfe88cd4e
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_95|theorem|semireducible|[]|propext+Quot.sound|e2545568d65f9421c34bb88f0be51941
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_96|theorem|semireducible|[]|propext+Quot.sound|3102769cf30a0a35a630dd63bb8b8da9
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_97|theorem|semireducible|[]|propext+Quot.sound|257e88efde7aab840cba171a4f2ff208
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_98|theorem|semireducible|[]|propext+Quot.sound|73329ee3802e8876862e118335ce1143
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_99|theorem|semireducible|[]|propext+Quot.sound|3aa2aeb05837216ea7c63282bd9e4054
RneFreeAlphabet.LocalSmall|RneFree.pv1._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|db1ae7f58024247830adf5bde46363cd
RneFreeAlphabet.LocalSmall|RneFree.pv1._simp_1_1|theorem|semireducible|[u_1]|propext|10287398b532096f30746e1f3702620d
RneFreeAlphabet.LocalSmall|RneFree.pv1._simp_1_2|theorem|semireducible|[u_1]|propext|719f1747625c9168ab3549e1450b9a60
RneFreeAlphabet.LocalSmall|RneFree.pv1|theorem|semireducible|[]|propext+Quot.sound|1b5c04d391761f13f6f243059e662616
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|2ebfe9e0128a51bb7e724b9770a1b908
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|03c11d258354a947719b13d058ad3ee7
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|aab1dc89810a48b2d682dde9780c38cd
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|7c444e686249227ee28048e82679181a
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|db89720d494270cbd034d757a0af74ea
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|fca334e09d07abaa92655c8fca9bd2a6
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|9d0f0dda7af4e0b98cf71c5d1d8be10c
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|16a2db5a3ba533170f8ba6167cba2067
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|4f1652532e19e2295f96d7bbed6ffc94
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|49d9170a34f07de19d3806bd35f8d741
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|67a40f96af8ebf657fdad7586ea0ca52
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|fd9030a9e5886e87200b42d4e6f46aff
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|9394a48fb44a6e201b434db72054feaf
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|503b2dafe827d465bd8a70ac65d5272f
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|8f5680ed1d4ea79b0c0fea971637eca7
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|05cfb7026f0ef0dd089333f36f6c9ccf
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|3f695c1b2e4e5674d21095c0826f4272
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|4d2446da78a1e8e882583c8f5d13c3d7
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|5e32215fa920255ec08e3551c7f7a2a8
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|7a502ea75321ff8c4b8a8ab90b00afb5
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|60adb78582c73a1ca87f1903bc14fc85
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|1198d1583bae9e70cab6d961e373850d
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|2a68150611581b781165736cf01fbfd4
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|debfd713055240350ac3a3d602efbe27
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|3838e61233d6e0e3a541da9aa1195c05
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_35|theorem|semireducible|[]|propext+Quot.sound|a552ac024e965f8b8a295c5f55f103a8
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_36|theorem|semireducible|[]|propext+Quot.sound|2c27cfb0380caf868f63f9f3647217aa
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_37|theorem|semireducible|[]|propext+Quot.sound|b812e9f4ea98e0b7de22340435cdb59a
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_38|theorem|semireducible|[]|propext+Quot.sound|d4b5a9b68cb02363cc3980fb51555d23
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_39|theorem|semireducible|[]|propext+Quot.sound|8dc50113b7e658513cd2a5b21f8733ec
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|9e3e54edc503af19eb3ee015e5e562ee
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_40|theorem|semireducible|[]|propext+Quot.sound|82469152009af3f68cb25952f233ee4f
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_41|theorem|semireducible|[]|propext+Quot.sound|a1b1edd0bd7b9e609ca3399c1a9c42ff
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_42|theorem|semireducible|[]|propext+Quot.sound|fbe805abb56cb21aca5ff3a3670cb2a7
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_43|theorem|semireducible|[]|propext+Quot.sound|3a83965e50552c6e80f9839c3a4ebc3e
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_44|theorem|semireducible|[]|propext+Quot.sound|19ff47bd15b5a3cd9408b98cb445c192
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_45|theorem|semireducible|[]|propext+Quot.sound|a15be3641dc33196800e0a68e6ffb123
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_46|theorem|semireducible|[]|propext+Quot.sound|969b8df0b4fef09482f1d9beba1d81ed
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_47|theorem|semireducible|[]|propext+Quot.sound|f0f842b465b4d99231776f288f40d026
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_48|theorem|semireducible|[]|propext+Quot.sound|17bb01c72f020b5401d30e294018c8ff
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_49|theorem|semireducible|[]|propext+Quot.sound|684b993024fb3c6306e496a1b2da4fc8
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|78b94abf4eb6e0441fe820926f01cffe
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_50|theorem|semireducible|[]|propext+Quot.sound|83f4a23d2ef1b8df2e5c09b488d53098
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_51|theorem|semireducible|[]|propext+Quot.sound|2a0663bf4209fb59e5ceb4590b458f24
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_52|theorem|semireducible|[]|propext+Quot.sound|90f70feb5599baabc990628c54e92adb
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|198d76413e5e162401cb35e1c3dab893
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|627b46edaa082a024338aaad78dcc493
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|b1d6a8bb391acb35228d46038fe8d4c1
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|0522914630aba22abff2dc569b207c60
RneFreeAlphabet.LocalSmall|RneFree.pv2._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|db1ae7f58024247830adf5bde46363cd
RneFreeAlphabet.LocalSmall|RneFree.pv2._simp_1_1|theorem|semireducible|[u_1]|propext|10287398b532096f30746e1f3702620d
RneFreeAlphabet.LocalSmall|RneFree.pv2._simp_1_2|theorem|semireducible|[u_1]|propext|719f1747625c9168ab3549e1450b9a60
RneFreeAlphabet.LocalSmall|RneFree.pv2|theorem|semireducible|[]|propext+Quot.sound|ea89d658a525fdd5373b8e4b44958e74
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|d71e05788fa84f87634a4a393e1eeb64
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|56f4304ad70178885e5841b1336bcbf8
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|e77e8bf9dffbcc68e686403b5e64ac15
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|846737ea7cdd03fb0964ed7edf3d8464
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|e5884b346a394e772e7fb40df601b4d3
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|ade76f499865f5d04c33ca2161004906
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|e6afedcfabf0461a22aa4bd537d49e5b
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|b675b4d939d8f191c5de8d2730d30901
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|6f80a080a3cd8bf34909fbbd7e8250ff
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|9635901b1c1a38ccd6befc675108639d
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|194ae89df075c8888b310b6dbc117db4
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|cc510d37a727ec19f915e7e37267e5ed
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|c474de739ee46cef415e091a3b7be9bf
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|6ce4ee163beee5ac3166fe2c2a6e5bab
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|778a35b14c29524c0c95e5b33d70660c
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|d4043fca15f05f8aee237c9a418a74ea
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|d48a3c9fb0aeffea3d383e9b03f65062
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|3415cffbdc9cb01d530c7b630b2c6bb6
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|f772d27e9405d85bbd260a0ada13d6da
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|da0eeb069e97f389f4e11908b17538ac
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|2028fa86401fd22053131568aa1e52db
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|e0a2651a4546daa794b53a51a5d4a4af
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|86a7735473207012711470b78e8b09c3
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|5c302bcfb755834092430ae792d019b3
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|512587e34ca794952d449ce14dcbe49a
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_35|theorem|semireducible|[]|propext+Quot.sound|311fa2cf21911dc2de7524ae168d4787
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_36|theorem|semireducible|[]|propext+Quot.sound|8edf5f88614a0fa594aeb68a932ded6c
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_37|theorem|semireducible|[]|propext+Quot.sound|07d82919b9d98a7769b3ea0c49a6b418
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_38|theorem|semireducible|[]|propext+Quot.sound|178763371e219439b21c061d5539fb24
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_39|theorem|semireducible|[]|propext+Quot.sound|c3dbb9796db4e8d216d87357ec8711d0
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|6d9900c627015ccee2e968cc86f051dc
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_40|theorem|semireducible|[]|propext+Quot.sound|c95badeda08c5d0e68fc0de653009c95
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_41|theorem|semireducible|[]|propext+Quot.sound|e91a91ddc386d9124a4ad5154b403d3e
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_42|theorem|semireducible|[]|propext+Quot.sound|74f10b61aa63046c9ac8a1972234f2c2
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_43|theorem|semireducible|[]|propext+Quot.sound|de39a6c620afce140ba8038d926c9045
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_44|theorem|semireducible|[]|propext+Quot.sound|ff764f7e1b51b6c9ce8f7dc002104dae
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_45|theorem|semireducible|[]|propext+Quot.sound|c3293d00fc20139899b1b732b09ed87a
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_46|theorem|semireducible|[]|propext+Quot.sound|200f922e271bf291b8f1c34297c9e907
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_47|theorem|semireducible|[]|propext+Quot.sound|7b56fcc83c731857630f95bcf67d4ab9
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_48|theorem|semireducible|[]|propext+Quot.sound|706f2a14345fa4a6705a0d55e3eac5e2
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_49|theorem|semireducible|[]|propext+Quot.sound|6851e26d28ddfdcbf4de78fe14633753
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|22611c98a9d8a537a5c0270ec55af39e
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_50|theorem|semireducible|[]|propext+Quot.sound|e439a307437dcdb943859b7a6b9fb068
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_51|theorem|semireducible|[]|propext+Quot.sound|cfc885a651f2318b22b97a34965bb971
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_52|theorem|semireducible|[]|propext+Quot.sound|f1b4e842ea7e6aa9d770adf39904d9fb
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_53|theorem|semireducible|[]|propext+Quot.sound|9485fd620b5794a3c98b50e8a67e151a
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_54|theorem|semireducible|[]|propext+Quot.sound|abc7cb4ed704b640a90990830b26ad7f
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_55|theorem|semireducible|[]|propext+Quot.sound|89bf2225e585fed575401978e7b03289
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|d60c0484e36d5c5ea2daafce522962c2
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|a6197866955367a401d36d78d3dbead8
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|976f9fae4ba262269e4f34770895bf66
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|21fbcdd3fdfc4609381859671cab5463
RneFreeAlphabet.LocalSmall|RneFree.rel1._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|15d3aa0fa0bf4cf654b8bbc4d86252f5
RneFreeAlphabet.LocalSmall|RneFree.rel1._simp_1_1|theorem|semireducible|[u_1]|propext|10287398b532096f30746e1f3702620d
RneFreeAlphabet.LocalSmall|RneFree.rel1._simp_1_2|theorem|semireducible|[u_1]|propext|719f1747625c9168ab3549e1450b9a60
RneFreeAlphabet.LocalSmall|RneFree.rel1|theorem|semireducible|[]|propext+Quot.sound|f882de05c205aba569ab23fed3732ef1
RneFreeAlphabet.LocalState|RneFree.Loc|def:regular5:safe|semireducible|[]|none|56fce86c8ee7399e3d1e31f57169aa90
RneFreeAlphabet.LocalState|RneFree.Pv|def:regular3:safe|semireducible|[]|none|57f5ca7792e18bd1fbf99d0f269c1434
RneFreeAlphabet.LocalState|RneFree.adv_cases|theorem|semireducible|[]|propext+Quot.sound|e4b80cc0d2a2edd17a6bf176f5cea8ee
RneFreeAlphabet.LocalState|RneFree.pv_fun._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|1a987d62e023ec15bf454b32652bcd98
RneFreeAlphabet.LocalState|RneFree.pv_fun._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|67fbca626b253cb7c004e59d1f8bc8ac
RneFreeAlphabet.LocalState|RneFree.pv_fun._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|f848142a5a74d956cc40afc0f088fe57
RneFreeAlphabet.LocalState|RneFree.pv_fun|theorem|semireducible|[]|propext+Quot.sound|f465b60cab370ec1a45969270284c7fa
RneFreeAlphabet.LocalState|RneFree.snoc_vals._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|7e679d7c05d396060d7c8cb08275a19b
RneFreeAlphabet.LocalState|RneFree.snoc_vals._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|9c9fd6b2dedea3fecd06e42c33c24ed4
RneFreeAlphabet.LocalState|RneFree.snoc_vals._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|f1f4b3d0f9f445c9cf820925d1b06cbd
RneFreeAlphabet.LocalState|RneFree.snoc_vals._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|40e7ab992412849e9d1d79b045664bd4
RneFreeAlphabet.LocalState|RneFree.snoc_vals|theorem|semireducible|[]|propext+Quot.sound|d448032efe690eff57bbd5f15c27b4fa
RneFreeAlphabet.Mixed|RneFree.Sg.G|def:regular11:safe|semireducible|[]|none|ccb5cd7a171cc74ea791568e1097e4a2
RneFreeAlphabet.Mixed|RneFree.Sg.Imp|def:regular1:safe|semireducible|[]|none|c3f480f0c8637678105a1c2ed58a3add
RneFreeAlphabet.Mixed|RneFree.Sg.bU|def:regular5:safe|semireducible|[]|none|b2e721cce93cba5e3d0bb7b96594b909
RneFreeAlphabet.Mixed|RneFree.Sg.bV|def:regular5:safe|semireducible|[]|none|7130447cc8e1c273cff7db8d1d7f255f
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|e1a75a0f76835e09ea383ac825631891
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|cc14cea012a49abddca666d300dfe58a
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|8db371f231f5f7c13a7fe6071e06cf9a
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|4341d161674d550514c92abe9de02642
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|2151ae0a02fecf2d60641f661896a39e
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|f9989186d4916b98eb7ea795969d4ce8
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c032e1e8ddc948872af9acdc4a7578aa
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|914cc0149684d79c7aabffef2e9b0363
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|adbacafe8fc002012d6c795a97bc3aa4
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|7a44a2674e629d5f27d605b591cabe68
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|a9ef48250578171aba728ed3c2dd79d9
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|d6ed553c4f83c38df3cea27419c66952
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|9bab4c7790d11b4000403825a6372664
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|ed96c12875359c7c7acef12d99cb84cf
RneFreeAlphabet.Mixed|RneFree.Sg.block_high._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|889ef4bc283faf3c202f50f6db4faf3a
RneFreeAlphabet.Mixed|RneFree.Sg.block_high|theorem|semireducible|[]|propext+Quot.sound|d974983e88611b4b2d53542fcea2b10e
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|d994a9ed21483fd378c976073030dd64
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|914cc0149684d79c7aabffef2e9b0363
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|a9ef48250578171aba728ed3c2dd79d9
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|1307ab9335bc4b11052d6ecf86133270
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|4c62ad576d270ad87e8bdb879d7d0bcb
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|e84bb5a3a24fc5740c17f8884efbe5b1
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|2b14d93d848fb27157602487a3d1c9a6
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|a6ee344fc37fd5ac8df44b8a614ef35a
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|cf2382f6fe8d6d3e5b9fc3cafc881078
RneFreeAlphabet.Mixed|RneFree.Sg.block_low._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|6a42b89fc670f7e24d00ad1df468e92b
RneFreeAlphabet.Mixed|RneFree.Sg.block_low|theorem|semireducible|[]|propext+Quot.sound|aa3dd1675cd774ead7979360e1046c1a
RneFreeAlphabet.Mixed|RneFree.Sg.del_cases._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|fea88d8cc5cc7a7a78087aa8996ea948
RneFreeAlphabet.Mixed|RneFree.Sg.del_cases|theorem|semireducible|[]|propext+Quot.sound|d723a6aad009112d3c382986bf2ec7ac
RneFreeAlphabet.Mixed|RneFree.Sg.del|def:regular11:safe|semireducible|[]|none|e3f68cde594fc7b32f403b24e6012b99
RneFreeAlphabet.Mixed|RneFree.Sg.dr|def:regular12:safe|semireducible|[]|none|177403c0412ffa9c49e1b523b98b79a2
RneFreeAlphabet.Mixed|RneFree.Sg.in_rp|theorem|semireducible|[]|propext|15a20b6a9b805ca0cc26756ca2988e41
RneFreeAlphabet.Mixed|RneFree.Sg.lead._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|45993754aeb039f73950d44835a14aa4
RneFreeAlphabet.Mixed|RneFree.Sg.lead._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|37dab2f5efed38faa0880ea5142573bc
RneFreeAlphabet.Mixed|RneFree.Sg.lead._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|0249a34aa5345c5b5309c64407141905
RneFreeAlphabet.Mixed|RneFree.Sg.lead._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|597d6742b7dfcba547eb4c8eff3db706
RneFreeAlphabet.Mixed|RneFree.Sg.lead._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|4a8641a2ad6368fb1ae66b42db5164a4
RneFreeAlphabet.Mixed|RneFree.Sg.lead._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|3f0e1bf3dafb04f828474c359c6e682b
RneFreeAlphabet.Mixed|RneFree.Sg.lead|theorem|semireducible|[]|propext+Quot.sound|981718e70b89b54a9159a4b8a376d7b1
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|6a45a8b6773cdc34791d817a220ede08
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|dba9d0d659c4db098958437086838d5d
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|66b2c8b12831ef53050dd463b4f59ebc
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|85a45fd0d957b68ff653ddeb2671126f
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|067f4ac5264ff0e8625e40add1d56b6c
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|a99ddc4f55b48a1a62ce7623e0e71b0a
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|2d9df27396fe2629803bf17792af94fb
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|7ade025e4a8f2b7de0d3ee5f7c20532c
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|11b1c3b7481705bcceb19c294da8b063
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|5d1a1055e0aadc4cf57d93c459e1c720
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|215e45133a5cf8d876909947d775b473
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|32958abeb233910e75b7b3daac872ccb
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|f44f753fc937ddcbb5d0ac743afcdae3
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|bf1e53a2ee897f0f87df615f1b1f72d1
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|03ef00ab5a22d8772a02658c38b3e51e
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|a9af4f1fc69202b56fb7c96dd06df3ef
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|4748a6d051a2d3f5b4b7ea7d040d5cf5
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|104b7924271b5790916fb085c332890a
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|f6e38e484da94ab04cac137983dc2a55
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|de7adde2fa8886352bf4a2159e61a231
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|0aa6e64462d9d8393367b65d6404e918
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|0236034ffeebf10c6e0e171cbd0b33e6
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|da75b5f70adc2513303ab878835d8a46
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|c835ffe3821a4909fda388b7ec208f66
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|0713e96d563bd9e83fdeb57a75cb1f8b
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|b9d9fb6c9c6fd1e1dcbfe3264c5e4fcc
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|5b1f1e73976e8f1e088b0d15e578d295
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|cdd47a3e47e86965bc385184e3296c55
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|953af948d8132fbe79b214418ba2c0ee
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|d0ee1863a144aef0991f4823c78eedb9
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|3f03ec2e9c5c0d0aed365974ed67a8cf
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|d595f4bb1c8cb257e2e955bae7d3123f
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|5796b3333cd1f97d561e9f9ddbdc35b6
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|b6f7430a125a7d81fa178669a572d371
RneFreeAlphabet.Mixed|RneFree.Sg.mixed_collision|theorem|semireducible|[]|propext+Quot.sound|4c1749c3baee17f8c45b467953d27668
RneFreeAlphabet.Mixed|RneFree.Sg.rm|def:regular4:safe|semireducible|[]|none|d2b6f9db056038d3b9861390ba114e6e
RneFreeAlphabet.Mixed|RneFree.Sg.rp._f|def:abbrev:safe|reducible|[]|none|e1e6398b71b5e3ca154cd5b5643c4551
RneFreeAlphabet.Mixed|RneFree.Sg.rp._sunfold|def:regular3:safe|semireducible|[]|none|89395da2f362e2a4861dfdcd26750256
RneFreeAlphabet.Mixed|RneFree.Sg.rp._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|53296dad860dea466ec75500ccb41b55
RneFreeAlphabet.Mixed|RneFree.Sg.rp.eq_1|theorem|semireducible|[]|none|d1cdda532eba714238f2c9bda22f0c8e
RneFreeAlphabet.Mixed|RneFree.Sg.rp.eq_2|theorem|semireducible|[]|none|0b294b330ac7503f86bb8613c88e6e22
RneFreeAlphabet.Mixed|RneFree.Sg.rp.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|161d8becd4ce0ad1d24f3fd820e7ca42
RneFreeAlphabet.Mixed|RneFree.Sg.rp_low._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|d1e139d54f0e41bd5b033b4a567730e9
RneFreeAlphabet.Mixed|RneFree.Sg.rp_low._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|cbecbee1b48aaf2ab0f19c0f327d8c6c
RneFreeAlphabet.Mixed|RneFree.Sg.rp_low._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|bb0b4316c2c67fef503a44a361fa2bf5
RneFreeAlphabet.Mixed|RneFree.Sg.rp_low._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|b6911b9f8318ba5546c9f1366e72e5fd
RneFreeAlphabet.Mixed|RneFree.Sg.rp_low._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|01b67d691b122105441b58db47d482c1
RneFreeAlphabet.Mixed|RneFree.Sg.rp_low._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|e788559db768553ee6ea38001e2c77cd
RneFreeAlphabet.Mixed|RneFree.Sg.rp_low|theorem|semireducible|[]|propext+Quot.sound|139456607fcafe7e29ac476d943ace42
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|27fa27eab113bd29ec20ec3f0830ffc4
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|2b2a5964c2c6a5c0aa0d11b76ca24f88
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|81dad10534b84b16e991460d43e9eaa1
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|fad42748eca8e96afeda6beef969b757
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|fd3b4094fdc372afe67ffeb51930e48d
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|88594df5ecf88100826696ea42dd2434
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|cd3e7b6e419233738dd0b7b000ddd391
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|ba4ca5b6ceeeab32aae1ef84d4de547a
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|18dadb124640754f6615d169f01a5879
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|a2dcacfc2517ea2309afa651da573e7c
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|3d12b72785121f6d37006befbb48b5c8
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|9ab712c035c7e096b5d3778d53e4c0d3
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|b273a4cfadb52af3a75a6343bde5eff7
RneFreeAlphabet.Mixed|RneFree.Sg.rp_run|theorem|semireducible|[]|propext+Quot.sound|76a6f5857f62c0520580f2627908acf7
RneFreeAlphabet.Mixed|RneFree.Sg.rp|def:regular2:safe|semireducible|[]|none|5b2b93d67f67fba4f51c843735af6bcd
RneFreeAlphabet.Mixed|RneFree.Sg.srun.eq_1|theorem|semireducible|[]|none|b1669e9a8742faae8cdfd7edb6b319c0
RneFreeAlphabet.Mixed|RneFree.Sg.srun.eq_2|theorem|semireducible|[]|none|9df1c065e01ce0f339ba86e734f302b6
RneFreeAlphabet.Mixed|RneFree.Sg.uv_len._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8ffe20892ed08435987f7153e12ae858
RneFreeAlphabet.Mixed|RneFree.Sg.uv_len|theorem|semireducible|[]|propext+Quot.sound|7b849e2f4811cd0064becdbf9abfff19
RneFreeAlphabet.Mixed|RneFree.Sg.uv_ne._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|b124d043c149f6a5a123ffd836d2ba71
RneFreeAlphabet.Mixed|RneFree.Sg.uv_ne._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|1a28152a38ddcc6b80a0729829282eb6
RneFreeAlphabet.Mixed|RneFree.Sg.uv_ne._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|60321abf12d482b8d256555f9e7cecc6
RneFreeAlphabet.Mixed|RneFree.Sg.uv_ne|theorem|semireducible|[]|propext+Quot.sound|a12fbf904fa999f0576d1910503b06f7
RneFreeAlphabet.Mixed|RneFree.Sg.wd._f|def:abbrev:safe|reducible|[]|none|2c4d20a601e3a2019524cdfcd6fb4941
RneFreeAlphabet.Mixed|RneFree.Sg.wd._sunfold|def:regular10:safe|semireducible|[]|none|96b1100565e77c349b1203bdf5fa4f8a
RneFreeAlphabet.Mixed|RneFree.Sg.wd._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|59bcfbbef0d0b8d58ceb0ed5b9beb957
RneFreeAlphabet.Mixed|RneFree.Sg.wd.eq_1|theorem|semireducible|[]|none|7f2007bebed52cb13a6d26312228281f
RneFreeAlphabet.Mixed|RneFree.Sg.wd.eq_2|theorem|semireducible|[]|none|965bdbd97dceafc82c663634b75570eb
RneFreeAlphabet.Mixed|RneFree.Sg.wd.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|f725cc2798f6fdc1ad9d42438ef79ad7
RneFreeAlphabet.Mixed|RneFree.Sg.wd_high._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|f786eefc0b36427a00d5e19e52f82da0
RneFreeAlphabet.Mixed|RneFree.Sg.wd_high._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|0006536e2c78297a35657e8376b1962e
RneFreeAlphabet.Mixed|RneFree.Sg.wd_high._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|b97849b5a19d045bae3a3479e28b982c
RneFreeAlphabet.Mixed|RneFree.Sg.wd_high._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|e90e8029648318337a473c1917e5a91f
RneFreeAlphabet.Mixed|RneFree.Sg.wd_high._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|dcd50f722c3c6fedd4d34a5c1778bb4a
RneFreeAlphabet.Mixed|RneFree.Sg.wd_high|theorem|semireducible|[]|propext+Quot.sound|ed45724c1ee6648573680ba77a13dbb6
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|0c47e094e7e04694333512d7ce77be98
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|21d96004190c6c9c33f3a1ea2ce3a369
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|e4ddc4ac55bc6dc497f7db42978120d1
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|490632d9c454992a09f41d7df529d899
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|cf1811dd99615665c337006b42e356d3
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|3940702c6892341f65462fc4cf4c2957
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|84bb085e1241a174ed7ce4d1497cbd85
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|1cba8f04432460d1c7a0a01f60ffb805
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj.match_1_7|def:abbrev:safe|instanceReducible|[]|none|016fb4df5c2216bff0f6525a0f135534
RneFreeAlphabet.Mixed|RneFree.Sg.wd_inj|theorem|semireducible|[]|propext+Quot.sound|14078a2bccded39ec4f58f75fce0c1e8
RneFreeAlphabet.Mixed|RneFree.Sg.wd_in|theorem|semireducible|[]|propext+Quot.sound|ea12d4a7f94e30d25a702a60136a2c18
RneFreeAlphabet.Mixed|RneFree.Sg.wd_len._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|b044288304170b7e4615663666bb57e0
RneFreeAlphabet.Mixed|RneFree.Sg.wd_len._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|8c89528651c930ab1024e0d8c87b64d7
RneFreeAlphabet.Mixed|RneFree.Sg.wd_len._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|6c9202e8de1bcf452e7e0943ab66969a
RneFreeAlphabet.Mixed|RneFree.Sg.wd_len._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|4fb2e9b04927de1295bdfa3c46ed7f9e
RneFreeAlphabet.Mixed|RneFree.Sg.wd_len|theorem|semireducible|[]|propext+Quot.sound|c0ca431fad68022a3c7421ea7cb90273
RneFreeAlphabet.Mixed|RneFree.Sg.wd_low|theorem|semireducible|[]|propext+Quot.sound|1dcb8aca57f21b23e0c0b75b4f20aca6
RneFreeAlphabet.Mixed|RneFree.Sg.wd|def:regular9:safe|semireducible|[]|none|4328b41ae458d9deac8965b54731b89a
RneFreeAlphabet.OddDouble|RneFree.Double.J.eq_1|theorem|semireducible|[]|none|1cb98b0ece27baa37f718356f6f26388
RneFreeAlphabet.OddDouble|RneFree.Double.J|def:regular9:safe|semireducible|[]|none|4bca972b55db00b3a203444d31404ece
RneFreeAlphabet.OddDouble|RneFree.Double.Pair|def:regular4:safe|semireducible|[]|none|1e0a504cc9df0d0341bb8dbec8541ece
RneFreeAlphabet.OddDouble|RneFree.Double.Reduced._f|def:abbrev:safe|reducible|[]|none|ed6e35286f1706ed3c3f2e0f92407ef9
RneFreeAlphabet.OddDouble|RneFree.Double.Reduced._sunfold|def:regular11:safe|semireducible|[]|none|01711803ec6a390a98e30b3dff7bd48d
RneFreeAlphabet.OddDouble|RneFree.Double.Reduced._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|717239c7d79fce84dc38937373bff60b
RneFreeAlphabet.OddDouble|RneFree.Double.Reduced.eq_1|theorem|semireducible|[]|none|38b749d2018a4ce71d9425e951a47111
RneFreeAlphabet.OddDouble|RneFree.Double.Reduced.eq_2|theorem|semireducible|[]|none|a3da55fa43d643fc77e82b3feb9cd517
RneFreeAlphabet.OddDouble|RneFree.Double.Reduced|def:regular10:safe|semireducible|[]|none|adf323a42ac2a8c8bb9d50fb64337f66
RneFreeAlphabet.OddDouble|RneFree.Double.decJ|def:regular10:safe|instanceReducible|[]|none|4eb6ce5baefcbed1404f186b88f551b7
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|800022dab3165bc3919d3a2ee1e8d38a
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|dde46fc2b26f9eabdb51662bcc7e1a10
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|0b3c33053d8466a9a6b8f3007de0b1bd
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|910fffcd296b345a8017dc8cdc0f04e5
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|79541751bb5fe1507174ab6c56348622
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|977ff376dd3ab711d45f2c1175f678b6
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|6c951583e85f85ccf77e6aea454397bd
RneFreeAlphabet.OddDouble|RneFree.Double.distinct._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|d9d3048440941630473db2d2f9921f6d
RneFreeAlphabet.OddDouble|RneFree.Double.distinct|theorem|semireducible|[]|propext+Quot.sound|cd8a684c60fa7c11fb6b4428e3ea65a9
RneFreeAlphabet.OddDouble|RneFree.Double.norm._f|def:abbrev:safe|reducible|[]|none|699572a714adfce7a0a5cc1c7f8d3ea5
RneFreeAlphabet.OddDouble|RneFree.Double.norm._sunfold|def:regular12:safe|semireducible|[]|none|9286847f46b43ea3fcca1145607d532f
RneFreeAlphabet.OddDouble|RneFree.Double.norm._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|3a3cfb6015aa97c21331d54f43f778e6
RneFreeAlphabet.OddDouble|RneFree.Double.norm.eq_1|theorem|semireducible|[]|none|1d5696ea3e3b3465c44500b5ad5e5f42
RneFreeAlphabet.OddDouble|RneFree.Double.norm.eq_2|theorem|semireducible|[]|none|f2fa64676b3b08eceb7db08be7e24d5c
RneFreeAlphabet.OddDouble|RneFree.Double.norm.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|cc8f4a93c725aa72276ee689086bc615
RneFreeAlphabet.OddDouble|RneFree.Double.norm|def:regular11:safe|semireducible|[]|none|abf841922c86ec4503dd19d0aeaa6428
RneFreeAlphabet.OddDouble|RneFree.Double.phase._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|0560bf2463d678e0aae263763bffd007
RneFreeAlphabet.OddDouble|RneFree.Double.phase._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|f60c768071e35a48d6c89447f2825bc9
RneFreeAlphabet.OddDouble|RneFree.Double.phase._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|2bdbff8774b4dd32b2a6f1c917ad7334
RneFreeAlphabet.OddDouble|RneFree.Double.phase._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|760019df26493df93dadf920f98733a7
RneFreeAlphabet.OddDouble|RneFree.Double.phase|theorem|semireducible|[]|propext+Quot.sound|ba2fc6b198f2fce59d429cdc63940c7d
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|504aa37b98ee5d85045c35b26ff4740c
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|2b897906e4d4d14f4ea563117e157732
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|5c34ee2ee202e3bbe8179afeafce2acf
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|492ee940264eb8753697648ce2832f91
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|3375f57af6b146196400cd0ccd071ab4
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|9c59ca7b1353bb312d85284d00fccbb2
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|0fbf036f22f7b45dee745bfdbb9e9958
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|4d59996ae32ede0666f48bbe5f489dcd
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|5acc3f25b5f06929e7ffec04f08ec916
RneFreeAlphabet.OddDouble|RneFree.Double.preserves._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|ab57be14d83719c52af26f245ce9e87b
RneFreeAlphabet.OddDouble|RneFree.Double.preserves|theorem|semireducible|[]|propext+Quot.sound|1030833d7532762a0c7e6273701c6d1e
RneFreeAlphabet.OddDouble|RneFree.Double.reduced|theorem|semireducible|[]|propext+Quot.sound|9b66d92e08ee3d0d674a118d23a7b4c6
RneFreeAlphabet.OddDouble|RneFree.Double.same_iff._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|2f7a048ac6bba434945a9649457f660f
RneFreeAlphabet.OddDouble|RneFree.Double.same_iff._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|4033dc803e25d785a07be030876506c2
RneFreeAlphabet.OddDouble|RneFree.Double.same_iff._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|08bd30f8410f11429e573c3bbc10f2d2
RneFreeAlphabet.OddDouble|RneFree.Double.same_iff._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|dec8cea84df3fa28c98648a312d3ba97
RneFreeAlphabet.OddDouble|RneFree.Double.same_iff._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|dd60fbbf4761204c0c42931dca7dfadb
RneFreeAlphabet.OddDouble|RneFree.Double.same_iff._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|b319c9c9ac881e75a56f372bade4a1a8
RneFreeAlphabet.OddDouble|RneFree.Double.same_iff|theorem|semireducible|[]|propext+Quot.sound|6ed5ff71dc602f2d1c392c6f56b504a4
RneFreeAlphabet.OddDouble|RneFree.Double.sample._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|025dc288b93ac171f5c24510d5f54e3c
RneFreeAlphabet.OddDouble|RneFree.Double.sample._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|63a0ce2beb7b349b534ec38a8e12f792
RneFreeAlphabet.OddDouble|RneFree.Double.sample|theorem|semireducible|[]|propext+Quot.sound|b3686f33ffaa98826b054bed852a06c8
RneFreeAlphabet.OddDouble|RneFree.Double.unique._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|b2c494816268444d24b921252117d42e
RneFreeAlphabet.OddDouble|RneFree.Double.unique._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|88707883dbd98ff50a88f73af7c4f994
RneFreeAlphabet.OddDouble|RneFree.Double.unique._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|7642c64affd6a854775a581cc01d69ed
RneFreeAlphabet.OddDouble|RneFree.Double.unique._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|a7191fcd0f874d1877f50349598157bc
RneFreeAlphabet.OddDouble|RneFree.Double.unique._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|17954af572e09d7420e9c4ccdafbfc5c
RneFreeAlphabet.OddDouble|RneFree.Double.unique._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|c5160d232cb564b14f8b26d5793364b3
RneFreeAlphabet.OddDouble|RneFree.Double.unique|theorem|semireducible|[]|propext+Quot.sound|8436ac3447723917a3f7380074d3c9b7
RneFreeAlphabet.OddDouble|RneFree.dig.eq_1|theorem|semireducible|[]|none|e2ed83e626b451a0dc7408712c1a52a9
RneFreeAlphabet.Patterns|RneFree.Coll|def:regular12:safe|semireducible|[]|none|9c1db555f60777df3c140c2e81c289b4
RneFreeAlphabet.Patterns|RneFree.Fol._f|def:abbrev:safe|reducible|[]|none|e0c89a3947282d4abde29a39b5e0d584
RneFreeAlphabet.Patterns|RneFree.Fol._sunfold|def:regular11:safe|semireducible|[]|none|5851004c8f82027b3d4aee7720a3002f
RneFreeAlphabet.Patterns|RneFree.Fol._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|f44e3e9d12ac6b12a2ac996052e4edbd
RneFreeAlphabet.Patterns|RneFree.Fol.eq_1|theorem|semireducible|[]|none|9062d3b5e7a4e2c0f5e25d9d86423a37
RneFreeAlphabet.Patterns|RneFree.Fol.eq_2|theorem|semireducible|[]|none|d9d842e4238348c329a5aa7f4f0ab79a
RneFreeAlphabet.Patterns|RneFree.Fol.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|c6f3e9ca3201d8697689cdd9a2f77b02
RneFreeAlphabet.Patterns|RneFree.Fol|def:regular10:safe|semireducible|[]|none|26194553711c483ffb4b6c0bd6f6c087
RneFreeAlphabet.Patterns|RneFree.In|def:regular2:safe|semireducible|[]|none|a4b1f3d85a3cadd89c70370007956b5a
RneFreeAlphabet.Patterns|RneFree.Pattern.casesOn|def:abbrev:safe|reducible|[]|none|6f3947b4537b3280e5026cdcb2fc613f
RneFreeAlphabet.Patterns|RneFree.Pattern.f10|constructor:RneFree.Pattern:9:1:8:false|semireducible|[]|none|37d63d403d28f1af1de7ef805774c423
RneFreeAlphabet.Patterns|RneFree.Pattern.f1|constructor:RneFree.Pattern:0:1:7:false|semireducible|[]|none|9250f4a2e61825ecabaa5959316346a5
RneFreeAlphabet.Patterns|RneFree.Pattern.f2|constructor:RneFree.Pattern:1:1:10:false|semireducible|[]|none|da1e06f8dd02fd6f04e6a1ea733053a8
RneFreeAlphabet.Patterns|RneFree.Pattern.f3|constructor:RneFree.Pattern:2:1:10:false|semireducible|[]|none|1f2f826cb05cc237e8e51de1c553887a
RneFreeAlphabet.Patterns|RneFree.Pattern.f4|constructor:RneFree.Pattern:3:1:11:false|semireducible|[]|none|51582ace2a5e6e61b31e64050dc67977
RneFreeAlphabet.Patterns|RneFree.Pattern.f5|constructor:RneFree.Pattern:4:1:4:false|semireducible|[]|none|7a790454dfca089235c98a3028fd8764
RneFreeAlphabet.Patterns|RneFree.Pattern.f6|constructor:RneFree.Pattern:5:1:10:false|semireducible|[]|none|a20b61e5fbdf18eaa6d6236d94254f55
RneFreeAlphabet.Patterns|RneFree.Pattern.f7|constructor:RneFree.Pattern:6:1:14:false|semireducible|[]|none|c43bc789f9e651221148eadf0a4e4f09
RneFreeAlphabet.Patterns|RneFree.Pattern.f8|constructor:RneFree.Pattern:7:1:6:false|semireducible|[]|none|fd4ac1faa76c93307873bb4ab319d7b9
RneFreeAlphabet.Patterns|RneFree.Pattern.f9|constructor:RneFree.Pattern:8:1:8:false|semireducible|[]|none|926ace1b7ada4c41dd12db456d50329a
RneFreeAlphabet.Patterns|RneFree.Pattern.recOn|def:abbrev:safe|reducible|[]|none|a97462c985888645d5cce248602e0f4a
RneFreeAlphabet.Patterns|RneFree.Pattern.rec|recursor:1:0:1:10:false:false|semireducible|[]|none|2b362ac91ceb36e64788558c8ef5dd7f
RneFreeAlphabet.Patterns|RneFree.Pattern|inductive:1:0:false:false:0:false:[RneFree.Pattern.f1, RneFree.Pattern.f2, RneFree.Pattern.f3, RneFree.Pattern.f4, RneFree.Pattern.f5, RneFree.Pattern.f6, RneFree.Pattern.f7, RneFree.Pattern.f8, RneFree.Pattern.f9, RneFree.Pattern.f10]|semireducible|[]|none|e702e84a218bbf0a5f2086892607c653
RneFreeAlphabet.Patterns|RneFree.adv0|theorem|semireducible|[]|propext|944c738ad2180ce4186982e96d7dd939
RneFreeAlphabet.Patterns|RneFree.adv1|theorem|semireducible|[]|propext|7551c2676c9dbc3a45b8ae0ed175c1f1
RneFreeAlphabet.Patterns|RneFree.adv2d|theorem|semireducible|[]|propext|c7b6cb7561e32f0f333b9ea8772a9458
RneFreeAlphabet.Patterns|RneFree.adv2f|theorem|semireducible|[]|propext|5847ea53bce2ffde4ed28f6dab096fa3
RneFreeAlphabet.Patterns|RneFree.adv2u|theorem|semireducible|[]|propext|564249edac2fecf969fd72a1005ffc86
RneFreeAlphabet.Patterns|RneFree.adv3|theorem|semireducible|[]|propext|3374b18d164039f9bb91336c8fea0e83
RneFreeAlphabet.Patterns|RneFree.cmp._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|521e6bb3796fd84903a4fca6aac7b6a5
RneFreeAlphabet.Patterns|RneFree.cmp._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|25259f8c6dc46521a2c40b0695ca60d1
RneFreeAlphabet.Patterns|RneFree.cmp._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|b41de33d2f669dcdf6a276a0df335784
RneFreeAlphabet.Patterns|RneFree.cmp._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b571e0b4cc420d43f4892dc7c32a65b7
RneFreeAlphabet.Patterns|RneFree.cmp._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|4e522b15fb971726af880917bec277f2
RneFreeAlphabet.Patterns|RneFree.cmp|theorem|semireducible|[]|propext+Quot.sound|73ca1ae0f2d1e69c92756df20c509d36
RneFreeAlphabet.Patterns|RneFree.coll2._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|76c0e7dce278e4450705a1256a24e6ba
RneFreeAlphabet.Patterns|RneFree.coll2._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b45863fb500f27281621eac47b05a97a
RneFreeAlphabet.Patterns|RneFree.coll2._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|42117cfc2fac81531ef81cfd7486241b
RneFreeAlphabet.Patterns|RneFree.coll2._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|418c028d2ca05f2fa1a6368d1b8c3baf
RneFreeAlphabet.Patterns|RneFree.coll2|theorem|semireducible|[]|propext+Quot.sound|2beb30bee1eee25bd765189f5829a66c
RneFreeAlphabet.Patterns|RneFree.coll6d._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|1e9db8e9a8ba4c2e7582d76f1b81c947
RneFreeAlphabet.Patterns|RneFree.coll6d._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|5a76379404ba80644d6faeaf40421e42
RneFreeAlphabet.Patterns|RneFree.coll6d._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|6fa3348cf26d0912bdd959b372284a61
RneFreeAlphabet.Patterns|RneFree.coll6d._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|ba237bd4ae60a0ebc26a647032e381c0
RneFreeAlphabet.Patterns|RneFree.coll6d._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|2984816bb51d67e9a9036b171cba3383
RneFreeAlphabet.Patterns|RneFree.coll6d._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|74593a7fc95c4343dfa7bed4d196424f
RneFreeAlphabet.Patterns|RneFree.coll6d._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|ef51d1d98b150b23189d0eba0898ce89
RneFreeAlphabet.Patterns|RneFree.coll6d|theorem|semireducible|[]|propext+Quot.sound|43e71796e7203b37e39782ade1f7dada
RneFreeAlphabet.Patterns|RneFree.coll6u._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|3c819242abff9b147306c8ce179a4a51
RneFreeAlphabet.Patterns|RneFree.coll6u._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|5a76379404ba80644d6faeaf40421e42
RneFreeAlphabet.Patterns|RneFree.coll6u._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|96b47be2172416e0e96fbdc4ba4de941
RneFreeAlphabet.Patterns|RneFree.coll6u._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|90bf4f687f7149945a4fbc54374625ba
RneFreeAlphabet.Patterns|RneFree.coll6u._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|66ca874201fab613e0546f3f73c00fe5
RneFreeAlphabet.Patterns|RneFree.coll6u._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|67533161caaba7259b02a03c1e31e2c0
RneFreeAlphabet.Patterns|RneFree.coll6u._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|57d508df76427e478c8c942b43570ee4
RneFreeAlphabet.Patterns|RneFree.coll6u|theorem|semireducible|[]|propext+Quot.sound|73c9dbda4a063182856793ec68652ec1
RneFreeAlphabet.Patterns|RneFree.coll7._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|adccc94d7183a47aa16871582aaa7820
RneFreeAlphabet.Patterns|RneFree.coll7._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|f2fc66acd6d26b9cddbd02e17d4af241
RneFreeAlphabet.Patterns|RneFree.coll7._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|694f1037bedd49cdcb6aad039c564bd3
RneFreeAlphabet.Patterns|RneFree.coll7|theorem|semireducible|[]|propext+Quot.sound|621a1a3bf8974908e29c5b6db9f08963
RneFreeAlphabet.Patterns|RneFree.coll_mk._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|7f05f19ceca9ec63a144fa78849f80d3
RneFreeAlphabet.Patterns|RneFree.coll_mk._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|4118418fb8bacf71b3d5dc2442951afa
RneFreeAlphabet.Patterns|RneFree.coll_mk._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|9a9057cd4bce082920034088ee86f808
RneFreeAlphabet.Patterns|RneFree.coll_mk|theorem|semireducible|[]|propext+Quot.sound|f6ec4984c191d74cf46c356d68a747f7
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|f686de0aa5823961177015c4a7f5896b
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|f002d3c26b1cb22099733804b50e9a9a
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|fc4b9d0df3bfbc8b0b0a8893eeb763a6
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|ae093e0fe4631173d2f8a3824a1e7517
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|06b16beedad788cb40ad6ef84e4353fc
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|c4abe3195d82a759277ab2c2f6e49c6c
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|479a63529ea536ddc6609d6922d08fa6
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|2dc72ed278536519a6589eb401fd81f2
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|4d6db23d52da8467f6f7bfc0ef1206a4
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|f73d84c7b6e0f881a973ff67c39295ba
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|c934637396c193942281037fcfa6b396
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|eac35206dd0b47ee91703cb48ed46157
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|0dee12753f1fcdb9157a8d95e57a2367
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|e71bc941226439dcf12f6cf7c2a6f2a3
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_35|theorem|semireducible|[]|propext+Quot.sound|d970d7b3d6d2e832bdf5e461bf834bb6
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_36|theorem|semireducible|[]|propext+Quot.sound|af65240a889aee550b915de07082c93a
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_37|theorem|semireducible|[]|propext+Quot.sound|2f2d84b1c226fca274f4632d07052c73
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_39|theorem|semireducible|[]|propext+Quot.sound|ace2789edced088b15d1bdec2e339dcd
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|603ebfb8a55fce40a960fd5c797567d5
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_40|theorem|semireducible|[]|propext+Quot.sound|c0a33386ac489898c7b3329b24b81caa
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_41|theorem|semireducible|[]|propext+Quot.sound|043787ddd90637350df6c88401806c36
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_43|theorem|semireducible|[]|propext+Quot.sound|4b674e53b5f2da30bd99a161444d23fb
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_45|theorem|semireducible|[]|propext+Quot.sound|8263cdee0446a80f3205fb70a4f026f0
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_46|theorem|semireducible|[]|propext+Quot.sound|329de685575f3949639e2df883102b50
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|d20274b5cfc08dda2ad31164ae09ed42
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_50|theorem|semireducible|[]|propext+Quot.sound|f1a9991b6f9ee8c9771bd8649b435b5c
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_52|theorem|semireducible|[]|propext+Quot.sound|570da548d7b811904b7afd0eb06ccf53
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_54|theorem|semireducible|[]|propext+Quot.sound|1bda85aed462cfd4a91015409b0fa272
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_58|theorem|semireducible|[]|propext+Quot.sound|bb0e117e35080e7fa928acf6590e36f8
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|4cc34a51195cbceab7befb220fb773a5
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_60|theorem|semireducible|[]|propext+Quot.sound|011c5911a211c7d50c05fdb5d6ba66d4
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_61|theorem|semireducible|[]|propext+Quot.sound|cab23dfd548336c30b7cdd3d719c59c7
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_62|theorem|semireducible|[]|propext+Quot.sound|64bc89364b1a4685d6c006c8bd3b4da6
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_63|theorem|semireducible|[]|propext+Quot.sound|e522486934c5e4b2a8cc6f9d2487892d
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_64|theorem|semireducible|[]|propext+Quot.sound|15dc5dcab195802a74ad9f11e3b1f25d
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_66|theorem|semireducible|[]|propext+Quot.sound|00829064ec4a2853913dd49c968e56bb
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_67|theorem|semireducible|[]|propext+Quot.sound|615ca0a98df0fff5e6294d6f404969dd
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_69|theorem|semireducible|[]|propext+Quot.sound|eac1c03200b673139c874de704f79906
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|e3884bad29124a2d9d90ea2507467308
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|07ce2d1c06ad2e681499e64561fc72ea
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|f966b84d993d9e4d90972a081a3360e7
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|e953fadff1d22f42623531e27aa228cb
RneFreeAlphabet.Patterns|RneFree.coll_of_pattern|theorem|semireducible|[]|propext+Quot.sound|34b637b474b9f0d52c71381f3277f681
RneFreeAlphabet.Patterns|RneFree.exists_pre._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|3cee5c9c43a79b5d90959da79ba6220b
RneFreeAlphabet.Patterns|RneFree.exists_pre._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|d9de9a948f12212dc1296616a00ef249
RneFreeAlphabet.Patterns|RneFree.exists_pre._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|ca611bbf6de237317442c9e9436ffbd5
RneFreeAlphabet.Patterns|RneFree.exists_pre._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b38b8783cd9b7cb237d07d53278da446
RneFreeAlphabet.Patterns|RneFree.exists_pre._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|99df9a21714bac9af2c2ebc48b725f64
RneFreeAlphabet.Patterns|RneFree.exists_pre|theorem|semireducible|[]|propext+Quot.sound|11125715d1bcc6564e42cce1a5b4ca3b
RneFreeAlphabet.Patterns|RneFree.fol_app|theorem|semireducible|[]|none|89e4bc904b14a4d247a5a5e0e7b6097e
RneFreeAlphabet.Patterns|RneFree.fol_dig._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|690ef8563bbbb2ef064adecec2488417
RneFreeAlphabet.Patterns|RneFree.fol_dig._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|67feedafb1d1a43c0957e85743bd63cb
RneFreeAlphabet.Patterns|RneFree.fol_dig._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|e821d1c62e815dae3940eca46b2ee16d
RneFreeAlphabet.Patterns|RneFree.fol_dig|theorem|semireducible|[]|propext+Quot.sound|c38ca47ac9f10749144e5084392324c9
RneFreeAlphabet.Patterns|RneFree.in1|theorem|semireducible|[]|propext|06cf6569ac656a780417db5d097de89b
RneFreeAlphabet.Patterns|RneFree.in2|theorem|semireducible|[]|propext|ac6d6102695a0e3cc714edf5ee120430
RneFreeAlphabet.Patterns|RneFree.in_app|theorem|semireducible|[]|propext|3dca8452874f4549ca5a20e595721fac
RneFreeAlphabet.Patterns|RneFree.in_cons|theorem|semireducible|[]|propext|c9f79c65540d56458b51fd353a9ae8c0
RneFreeAlphabet.Patterns|RneFree.in_nil|theorem|semireducible|[]|none|9ed12ad96da24e7bd9c6c336665517f1
RneFreeAlphabet.Patterns|RneFree.in_rep|theorem|semireducible|[]|propext|5aaafc7378c241c2204ac805385566be
RneFreeAlphabet.Patterns|RneFree.km4._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|cb5ba8c68e6ef6e6b434a96006bc2ef4
RneFreeAlphabet.Patterns|RneFree.km4|theorem|semireducible|[]|propext+Quot.sound|8148d33ae47df87c7407349fbd434faf
RneFreeAlphabet.Patterns|RneFree.mod_split._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|3e1eb4d136cde3ebed3a1483f747def8
RneFreeAlphabet.Patterns|RneFree.mod_split._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|3a273e2e4e5038a2b88fb8adf0bf3c07
RneFreeAlphabet.Patterns|RneFree.mod_split._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|8dbe5108d48a41944aa992a1fe7a5e49
RneFreeAlphabet.Patterns|RneFree.mod_split._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b50ec54e41e2c4191f313125203e9198
RneFreeAlphabet.Patterns|RneFree.mod_split|theorem|semireducible|[]|propext+Quot.sound|682d79713a2583dd98f8daec7c326f04
RneFreeAlphabet.Patterns|RneFree.pair_facts._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|903ae566634c4a7befaa0681b330c024
RneFreeAlphabet.Patterns|RneFree.pair_facts._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|141abe0b510b967f2fcb93c793bcac10
RneFreeAlphabet.Patterns|RneFree.pair_facts._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|adf92e06da8d23df616b98910a307185
RneFreeAlphabet.Patterns|RneFree.pair_facts._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|554d528ca817a442928605d97e11ddea
RneFreeAlphabet.Patterns|RneFree.pair_facts._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|41b6d19227fa24ab2660aa90cf233d00
RneFreeAlphabet.Patterns|RneFree.pair_facts._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|7176ba21523bab38d535a5311144fb62
RneFreeAlphabet.Patterns|RneFree.pair_facts|theorem|semireducible|[]|propext+Quot.sound|f02fc7785ae98321112abad5f45e424f
RneFreeAlphabet.Patterns|RneFree.rep._f|def:abbrev:safe|reducible|[]|none|fe5f78016cc71be2a9f78fc65e0de394
RneFreeAlphabet.Patterns|RneFree.rep._sunfold|def:regular4:safe|semireducible|[]|none|16aa9ad5a423b598e70ae620e5c73527
RneFreeAlphabet.Patterns|RneFree.rep._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|18bae0cac1067781e8849d13ed59b4d9
RneFreeAlphabet.Patterns|RneFree.rep.eq_1|theorem|semireducible|[]|none|959253e6a1b95d9ff561c6f9437b3af3
RneFreeAlphabet.Patterns|RneFree.rep.eq_2|theorem|semireducible|[]|none|2897a7da41e0f6caaf467a8bf2cb8b35
RneFreeAlphabet.Patterns|RneFree.rep.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|fc916badd50f1a1bf7b4025b75b3671f
RneFreeAlphabet.Patterns|RneFree.rep_facts._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|45fc9414a64884bc2887ad5a8bd589f8
RneFreeAlphabet.Patterns|RneFree.rep_facts._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|0478fc6de7c8b83b5ac124e5a1a6bf2d
RneFreeAlphabet.Patterns|RneFree.rep_facts|theorem|semireducible|[]|propext+Quot.sound|f8aee679ede89a11f2dda89a5d85a94f
RneFreeAlphabet.Patterns|RneFree.rep|def:regular3:safe|semireducible|[]|none|13ff1e879018a32ad9f4cabe76084322
RneFreeAlphabet.Patterns|RneFree.swap._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|dcf8e6c255ea7fb99c13fb82f6eab221
RneFreeAlphabet.Patterns|RneFree.swap._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|29ee6c69022ff9575a06674cb4846e3c
RneFreeAlphabet.Patterns|RneFree.swap|theorem|semireducible|[]|propext+Quot.sound|9137a6cdaa0f20f1a13d763a16cf2641
RneFreeAlphabet.ResidueClasses|RneFree.Q1|def:regular3:safe|semireducible|[]|none|f28cf8e5e3694dcef1f7f24b645608df
RneFreeAlphabet.ResidueClasses|RneFree.adv_eq_down._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|5e283c4dbfd0fa0e456b14594ea9ea0e
RneFreeAlphabet.ResidueClasses|RneFree.adv_eq_down|theorem|semireducible|[]|propext+Quot.sound|5db09ce5a5afb0e98159ccc42344770e
RneFreeAlphabet.ResidueClasses|RneFree.adv_eq_up._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|5e283c4dbfd0fa0e456b14594ea9ea0e
RneFreeAlphabet.ResidueClasses|RneFree.adv_eq_up|theorem|semireducible|[]|propext+Quot.sound|e4796add736b3f9a95f47bcafc0ea019
RneFreeAlphabet.ResidueClasses|RneFree.decode1._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|bcfda496bebb1b3bac522c698db763dd
RneFreeAlphabet.ResidueClasses|RneFree.decode1._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|a2576ed3cb45d54a396cf56b5bb6a8ca
RneFreeAlphabet.ResidueClasses|RneFree.decode1._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|37975cda4007d073ef590915127433a7
RneFreeAlphabet.ResidueClasses|RneFree.decode1._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|2222c8e952eb5cc2e6c8bf41d4a4cce5
RneFreeAlphabet.ResidueClasses|RneFree.decode1._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|b492e19f678c6a837e0392b16f12f725
RneFreeAlphabet.ResidueClasses|RneFree.decode1._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|b492e19f678c6a837e0392b16f12f725
RneFreeAlphabet.ResidueClasses|RneFree.decode1|theorem|semireducible|[]|propext+Quot.sound|0c963c2ad8a447e60192c0eeffeb2456
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|980068b25dbd942232d8ce2d5379018d
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|d0f3953e8836515e88352cf6ad4badeb
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|6915dcd3a47530a484ce4658ba33d620
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|52fe877d4894cc2acddc3612c55d5898
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|53d4cf249de5ac24c9ccf7dd0ac05b1c
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|200d20921d4afa99d555fdd711810b34
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|f47bc4256f064609bfeb4292d2948abc
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|44cd8e6a9920d2f12bf65bd55204f224
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|ce172198ae56db7a7c8fab4344673783
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|555e7f15d366041c1d582fd21cd4ea8b
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c479a0d0015d0c1b865bb5fe46ab0ae4
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|31c39d225361698cca8e7765d643de45
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|f5203c9e82ea5d812ad75bc0a926f9e8
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|9231c5e24483bfc3c8017fc65661b101
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|d6079532b38a75474abc7490489d2ed1
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|c0802c1f4786763fd6dd544628829f3e
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|8ffb9ce18931089994385c68761bcf39
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|f328bce58028ddb45b137807faddfc7f
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|8601ea2b6d53962b3d898f81d0d5abdb
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|fa5f1a9b009d9c3c3966461c95e62477
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|24ab88d78c9730c7d3b75e38989cbbbf
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|965b2114c41c1f2b17d7748ea28d0e8b
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|36e103f4d93ce562e3eb4b783fd04ec5
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|eb0261309543d098841a55c70a3ac7be
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|2d73dcdf2847c67f860ddbbe6e2f5468
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|7415ad625100891f83f18b51cdf76343
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_34|theorem|semireducible|[]|propext+Quot.sound|c15aaece3c135fb6e6261c314f707b20
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_35|theorem|semireducible|[]|propext+Quot.sound|6ba2c4aca15cb6457ba13238d03d5eb1
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_36|theorem|semireducible|[]|propext+Quot.sound|4c06f2f6a00e3a5f4635fedde9d2a442
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_37|theorem|semireducible|[]|propext+Quot.sound|d75c326a668a8129f9a957ff467ae5c7
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_38|theorem|semireducible|[]|propext+Quot.sound|cf04cdd3cabfe80423fcc5dfa0e9e578
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|a8eb56084472a7002c86b63e957def39
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|719621459a1cf483e4784af9b90b93e1
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|baae753086516abfd0d5303c9dd06c13
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|d8e168161cf0b01ad990fd3859b69701
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|d6bfb9e68ba907f158e53b880f06b4a4
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|37975cda4007d073ef590915127433a7
RneFreeAlphabet.ResidueClasses|RneFree.decode2._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|3804dc69eba826c471e5b91fd148efc3
RneFreeAlphabet.ResidueClasses|RneFree.decode2|theorem|semireducible|[]|propext+Quot.sound|4cc0e3403d7b45662ce87b244e1c47c8
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|f12448490dba691618d007834ac89f9c
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|dedaf2edbf5311f572312bd4eb1d6be5
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|e57f8891284212fb47e08a1afb02d046
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|ee5ed41e8f8ac24e6527ca3da9661024
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|4bbbc8bb79209792b86ffb52d6a3032e
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|bbfbd9e6efb2aaeda760c8fab571ccec
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|d498e81c0684476c5d66ee0b8806b3a8
RneFreeAlphabet.ResidueClasses|RneFree.path1._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|72a41911b695cfd59b5b1bca4771c456
RneFreeAlphabet.ResidueClasses|RneFree.path1|theorem|semireducible|[]|propext+Quot.sound|c8f75870ec2b40cd03c4b05bae7d9f98
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|0e01dad87da5a819e9847ff90c7838ab
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|7bb9d6c1a02a7e5f74b746fc0df36509
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|7c6892ed08e2bd782bd62382e7dc7cad
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|cad9f25821cb2269d52c6bafb61198f1
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|aadd9906ce9e48cf17965fc042b75034
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|507be04cc0c125d0565f5d36d7053196
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|b824a6773b3e70b1455cf49767b4ac7e
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|b7c5b9ce018b79d2bee77337d82704b6
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|2808edc3abee1a1a650d835a0e80bdb7
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|8702f9182fedbd40c4cb15399aa29867
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|a691a7f98405aa6a362f284283c4a897
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|ae2bf31b28b70562d210b19a99d525b2
RneFreeAlphabet.ResidueClasses|RneFree.path2d._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|babbed837b7d131a56f1b25a77c28944
RneFreeAlphabet.ResidueClasses|RneFree.path2d|theorem|semireducible|[]|propext+Quot.sound|c5ae1e5fa7cd5a124d4627877e2739d6
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|cea2d398946aca996075aedcda13a786
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|756b5b790d70c9e45c426e40be0be12b
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|0ee9be38b64d40c2dae8ef61eff7d6c5
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|9a353f0cb8f8af5db938670bc468b8d4
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|aadd9906ce9e48cf17965fc042b75034
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|4ec5a6a0c4c7a348acee2c912cc03788
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|2148331a04666bdffaf009221afa9cec
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|3408249f2076bc00dee0f5d337b70ab7
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|2808edc3abee1a1a650d835a0e80bdb7
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|c7da4691526b8f929c84eea9a73bb062
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|e36f9a1a10308e8f510bf2bc5317a11c
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|b5ffe06b5311a8947e1ef681b42a763f
RneFreeAlphabet.ResidueClasses|RneFree.path2u._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|cb0c6e43f2e68944168a20f1e87b1927
RneFreeAlphabet.ResidueClasses|RneFree.path2u|theorem|semireducible|[]|propext+Quot.sound|b7e1ab761d1778d037c4055c1797813b
RneFreeAlphabet.Series|RneFree.Double.C|def:regular4:safe|semireducible|[]|none|0639c70fd674701a11c3c3406349f205
RneFreeAlphabet.Series|RneFree.Double.Words|def:regular5:safe|semireducible|[]|none|ea7cfb3d9285613ba0077c06b9725e84
RneFreeAlphabet.Series|RneFree.Double.counts.eq_1|theorem|semireducible|[]|none|0836a26fceaf7ad23df6a7075f713027
RneFreeAlphabet.Series|RneFree.Double.counts.eq_2|theorem|semireducible|[]|none|f7e674ef19cf04da32635fd9dd52f701
RneFreeAlphabet.Series|RneFree.Double.initial._proof_1_1|theorem|semireducible|[]|none|912330ff540f54e09b62899590961656
RneFreeAlphabet.Series|RneFree.Double.initial|theorem|semireducible|[]|none|912330ff540f54e09b62899590961656
RneFreeAlphabet.Series|RneFree.Double.label.eq_1|theorem|semireducible|[]|none|7472f5d4c81ce36940d83b3b5127591b
RneFreeAlphabet.Series|RneFree.Double.labels|theorem|semireducible|[]|propext+Quot.sound|2ecdc117d633723648bbea38b800ab5e
RneFreeAlphabet.Series|RneFree.Double.label|def:regular12:safe|semireducible|[]|none|6cf35a7cd87d14bb73580b760e439e2f
RneFreeAlphabet.Series|RneFree.Double.recurrence._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|466a8992d4e7693fa7b2c2e073f5622e
RneFreeAlphabet.Series|RneFree.Double.recurrence|theorem|semireducible|[]|propext+Quot.sound|ea5ef963db24e5f1593e951fafcdb7e5
RneFreeAlphabet.Signed|RneFree.Sg.R_mono._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|9e6b56ddeaf5b5b5e0d93465aba24513
RneFreeAlphabet.Signed|RneFree.Sg.R_mono|theorem|semireducible|[]|propext+Quot.sound|244dbb02e1fd24cc7867b9c43eaa357b
RneFreeAlphabet.Signed|RneFree.Sg.cnt._f|def:abbrev:safe|reducible|[]|none|8d8de81c070c1748d3ecc2ff34a0c6ee
RneFreeAlphabet.Signed|RneFree.Sg.cnt._sunfold|def:regular15:safe|semireducible|[]|none|d536801a7e9db10a6821c6e6c996d8c9
RneFreeAlphabet.Signed|RneFree.Sg.cnt._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|6bd46caa0e5cf22d03826d13e0356fc8
RneFreeAlphabet.Signed|RneFree.Sg.cnt.eq_1|theorem|semireducible|[]|none|94ffbabd06031837d97c7f5b834ecf14
RneFreeAlphabet.Signed|RneFree.Sg.cnt.eq_2|theorem|semireducible|[]|none|8095fc903586f03a76708cb1bc5b9316
RneFreeAlphabet.Signed|RneFree.Sg.cnt_ge._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|181bebdeef25736457d47d2be7288407
RneFreeAlphabet.Signed|RneFree.Sg.cnt_ge._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|2db65d3d447398f186d688086b2376f1
RneFreeAlphabet.Signed|RneFree.Sg.cnt_ge._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|c8e03929a06c248773a6a9953a260cee
RneFreeAlphabet.Signed|RneFree.Sg.cnt_ge._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|03ca1e7b8e3b059ee3384299e14e2bd5
RneFreeAlphabet.Signed|RneFree.Sg.cnt_ge._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|b01fdb0c6d4a7fbb1a52d7d5084c7df2
RneFreeAlphabet.Signed|RneFree.Sg.cnt_ge._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|1739b14bdaca89ff605614150f5f585c
RneFreeAlphabet.Signed|RneFree.Sg.cnt_ge|theorem|semireducible|[]|propext+Quot.sound|a6c1baba948fee35f3b9c2d46903b6ec
RneFreeAlphabet.Signed|RneFree.Sg.cnt_le._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|ed05345c5daccc6ef798785c3a21fb14
RneFreeAlphabet.Signed|RneFree.Sg.cnt_le._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|2a46bbd63c5c3b8b1d88f446c109b468
RneFreeAlphabet.Signed|RneFree.Sg.cnt_le|theorem|semireducible|[]|propext+Quot.sound|863d6cccc47e137726306c9760d5f10c
RneFreeAlphabet.Signed|RneFree.Sg.cnt_stop._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|e2d32026d77b7f5884b7896ecefb923b
RneFreeAlphabet.Signed|RneFree.Sg.cnt_stop._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|12dd85dd9797aec454e64cb4882a7549
RneFreeAlphabet.Signed|RneFree.Sg.cnt_stop._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|2e103a5c840751aed2d9e289f0f9f69d
RneFreeAlphabet.Signed|RneFree.Sg.cnt_stop._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|23f5f8e5590437fdb124347090800e8f
RneFreeAlphabet.Signed|RneFree.Sg.cnt_stop|theorem|semireducible|[]|propext+Quot.sound|ad60c52177ab0f9dafe481300dcb1ca2
RneFreeAlphabet.Signed|RneFree.Sg.cnt|def:regular14:safe|semireducible|[]|none|05cce9a1746a14b834c5d914e24d052a
RneFreeAlphabet.Signed|RneFree.Sg.code._f|def:abbrev:safe|reducible|[]|none|fd2663524c7f91f4f681f15adb172c52
RneFreeAlphabet.Signed|RneFree.Sg.code._sunfold|def:regular5:safe|semireducible|[]|none|291bc1cb669d04bb5538676d709f280a
RneFreeAlphabet.Signed|RneFree.Sg.code._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|b5825101d2f53f8a0c5c2edab360f8c2
RneFreeAlphabet.Signed|RneFree.Sg.code.eq_1|theorem|semireducible|[]|none|2a511f9dde48fd2ee5e65b0d9bd67724
RneFreeAlphabet.Signed|RneFree.Sg.code.eq_2|theorem|semireducible|[]|none|c1fff286cbafc6e11fc4705705b32858
RneFreeAlphabet.Signed|RneFree.Sg.code.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|e39b4a7bf09238c50a2443bf550a4062
RneFreeAlphabet.Signed|RneFree.Sg.code_inj._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|0bbde41fbbc13e3a10d8fd951d7b2022
RneFreeAlphabet.Signed|RneFree.Sg.code_inj._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|fd19f1c02232cf96d89d94684736e68b
RneFreeAlphabet.Signed|RneFree.Sg.code_inj._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|6dcad191f5df7d6367a5704ec15cf476
RneFreeAlphabet.Signed|RneFree.Sg.code_inj._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|e8084cd48c2493078d9e4836edcd5aa1
RneFreeAlphabet.Signed|RneFree.Sg.code_inj._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|d820e5e9fb8381652e642a646e40b519
RneFreeAlphabet.Signed|RneFree.Sg.code_inj|theorem|semireducible|[]|propext+Quot.sound|8c3b0a46995360a28117c3a996425b00
RneFreeAlphabet.Signed|RneFree.Sg.code_lt._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|f278736193a2986be4ba49f6cc80e988
RneFreeAlphabet.Signed|RneFree.Sg.code_lt._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|dbb99b579ee69ef1c3b75c21d0632445
RneFreeAlphabet.Signed|RneFree.Sg.code_lt._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|20160de802da0136b54fa7efd7d85fb4
RneFreeAlphabet.Signed|RneFree.Sg.code_lt|theorem|semireducible|[]|propext+Quot.sound|b46f2a6a6473929338c274700716d937
RneFreeAlphabet.Signed|RneFree.Sg.code|def:regular4:safe|semireducible|[]|none|90e6fedc471bd8c2c9ef3ac5c0bb7aec
RneFreeAlphabet.Signed|RneFree.Sg.find._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|0e6ee676eb795103411cdc93f037ec63
RneFreeAlphabet.Signed|RneFree.Sg.find._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|a3b021095a665b899eff16f4fdb634f2
RneFreeAlphabet.Signed|RneFree.Sg.find._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|0ff4495387a4278d9a889ce5424e8287
RneFreeAlphabet.Signed|RneFree.Sg.find|theorem|semireducible|[]|propext+Quot.sound|002de3a362b768414c587ab8161598bd
RneFreeAlphabet.Signed|RneFree.Sg.lin_exp._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|cfba4eaee1485924083bb5757924cc0a
RneFreeAlphabet.Signed|RneFree.Sg.lin_exp._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|4c2646e2fd2611aa299120d1711c810f
RneFreeAlphabet.Signed|RneFree.Sg.lin_exp._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|567d1949eb007b2025f6de0a7d5688aa
RneFreeAlphabet.Signed|RneFree.Sg.lin_exp|theorem|semireducible|[]|propext+Quot.sound|e91e1ad55a31ed81c0ca6134f979c56e
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|c2e972a809035a811f58f93e480a44af
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|d15b81a6ed089ea3e8e2fa447a9448ca
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|d202ac343e1a7aa90c937070da4bcae4
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|dbb867ea024221b176f2504f630a3a9b
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|9999b8079c1326525ea869d7fdd914b5
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|08ea77dd828412912972cdf7e685caed
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|ade1522a1fc366a12ce4679c7b5a95c3
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|25827c95c4ae2e273e042cfb2783436c
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|f56fde1148fbb102a9cedc0748145933
RneFreeAlphabet.Signed|RneFree.Sg.pigeon._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|ac80edb0d19f4e410824ef690931822b
RneFreeAlphabet.Signed|RneFree.Sg.pigeon|theorem|semireducible|[]|propext+Quot.sound|10ce7f175b730f26fca907c175eba52a
RneFreeAlphabet.Signed|RneFree.Sg.poly_exp|theorem|semireducible|[]|propext+Quot.sound|7ac2c5324282ff592b910b5ce632509c
RneFreeAlphabet.Signed|RneFree.Sg.rows._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|67e3b9342e4fb1ba8c4fb934807ed396
RneFreeAlphabet.Signed|RneFree.Sg.rows._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|b8743af875a98fb387357fc291a67169
RneFreeAlphabet.Signed|RneFree.Sg.rows._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|54074defec91ac8bb6e59a336a0c7374
RneFreeAlphabet.Signed|RneFree.Sg.rows|theorem|semireducible|[]|propext+Quot.sound|f1f3dfe45ccddf9ed3d5302f9aa97ef0
RneFreeAlphabet.Signed|RneFree.Sg.srun._f|def:abbrev:safe|reducible|[]|none|8206c5869002dbcb1b99f339d8197beb
RneFreeAlphabet.Signed|RneFree.Sg.srun._sunfold|def:regular14:safe|semireducible|[]|none|9fbd0b1080eb756fceb8479a1c0a4110
RneFreeAlphabet.Signed|RneFree.Sg.srun._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|1174ec9881ffbc71f61421e66d98062b
RneFreeAlphabet.Signed|RneFree.Sg.srun.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|11a284945feda9a95b1c210ad01449bf
RneFreeAlphabet.Signed|RneFree.Sg.srun_app|theorem|semireducible|[]|none|2b216d224214dc053f556542b8d85f40
RneFreeAlphabet.Signed|RneFree.Sg.srun_mono._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e876cb0887124cae66fde101b3a03fdd
RneFreeAlphabet.Signed|RneFree.Sg.srun_mono|theorem|semireducible|[]|propext+Quot.sound|23f935697544334f7c7c209f337ac7af
RneFreeAlphabet.Signed|RneFree.Sg.srun|def:regular13:safe|semireducible|[]|none|bde2761f934d61b27511f1db4f503dfb
RneFreeAlphabet.Signed|RneFree.Sg.tables._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c5b94403dcaf89f1ad640718e4a9841f
RneFreeAlphabet.Signed|RneFree.Sg.tables|theorem|semireducible|[]|propext+Quot.sound|6ba7795b6dae4f4e208d38c3554e1af1
RneFreeAlphabet.SmallLetters|RneFree.DEq|def:regular11:safe|semireducible|[]|none|2e4b82c5e800fe404fcb5205a4285d5c
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|cb51332f3c6b2ac52200f556c979156b
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|0fe9ce4facba3e5e2f67941cfeb3610d
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|5996da7884e10117cc2b7dd3e47d4cfb
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|45c9be89fbed8e4908eb51b7c20dd9ad
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|39803e5ca31b9535b8118c988e9869ec
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|fcf6685112104caa36ed13022939d89f
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|6ca7b0bad2aab3137797037182d52312
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|1679edc179796117ad0e605aff4ac6bc
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|723d7937487dfdd7ebe28d3dcdfdc794
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|b6f61b56a0c1a84db7089659829dc5df
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|b87239388c38ac8a24de06c07f7580b9
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|00b7286c533cc0f3ee85b272f48c2b1e
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|e881bc99779e5bb21e67ec03f8d76f5e
RneFreeAlphabet.SmallLetters|RneFree.clash1._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|32a4dd766399ed0c5e034df0719242c7
RneFreeAlphabet.SmallLetters|RneFree.clash1|theorem|semireducible|[]|propext+Quot.sound|4c2b1993ca85c0de7712bc7ce5e06030
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|2c101207433d46b0585aa3c4449a17ba
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|cc2bdbfcbab0180548d4502e63cb2889
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|38f3ef5a8db4a055bcd77dca675ccec2
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c21ae90194caed2f34a8218943f23208
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|546da9406c6a6d31040542241c3ea582
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|3ae9f36700997fec0249dae3cc5a5f7c
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|45e5c68b1b69c05fe8d32f2061e00f5a
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|312b256e101b958b99d7d7f912160578
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|523143569165231da235b519601c0cfe
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|98769ae1300f2561fbfe1a4995958f55
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|50d863ab979a40535920aeb06efff31e
RneFreeAlphabet.SmallLetters|RneFree.clash2._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|867ad94e82769ae54fc08106159cc43a
RneFreeAlphabet.SmallLetters|RneFree.clash2|theorem|semireducible|[]|propext+Quot.sound|226ae14eb261aaf1250cfa300066365a
RneFreeAlphabet.SmallLetters|RneFree.deq_tail._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|67ea4ec6368a6d63cba74ce8a14364fd
RneFreeAlphabet.SmallLetters|RneFree.deq_tail._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|41d840efea71f1ed210504f8c9b88ffd
RneFreeAlphabet.SmallLetters|RneFree.deq_tail._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|3ea88b3d083f334f08660b5205bc6f7d
RneFreeAlphabet.SmallLetters|RneFree.deq_tail|theorem|semireducible|[]|propext+Quot.sound|8e24a94f06fd00c154fbb32dd08561c3
RneFreeAlphabet.SmallLetters|RneFree.dig0|theorem|semireducible|[]|propext|702c8d77a9838bea4799e34d413be870
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|0d144414c0f6d06ec118f0a689b1d9dd
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|29be376f89fa33374def0a5e79df605a
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|5730e19b366622cad278050cfdc05369
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|22f550366f82f748bd000e322028cbc5
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|eb3dda63696add5a699de70e0d595fa9
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|b8d505a9575c23bc9c5063432c490987
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|4e0ba750a7a8106f5d06b200f015d17f
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|86d46931851d42522eec0d54521e5f41
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|ba09f2ba98ad021f286ed3b3ae1e7852
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|36b6a9566c00e18833e91455d7bd1262
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|d37946f2bfbb61583a997c4410bea329
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|3f22ace453be68bdccf591d7d3171377
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|351ac62ef10a832d5dc617c859dc180c
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|fa20356dfcba4e6d5a7ba9ec8307c1ef
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|e4ba250610b74d876b0c59a488ea0cef
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|bb273cc6bf5aa9cf87906e12bac8f2d3
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|6344cf25c793189ea30792ade8e4f71f
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|d7d39c107bcdbc730d9ca8dbc3f2c099
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|1b40df3cbfc5a2bb35fa3a245be4a0e8
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|0468fdba2b619f4eaef583ea2122a873
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|f88b74be03ca6098f3d8cee201324dad
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|342ca87948e37baab7a324605a9c39cc
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|0852d8d6778099ce00203501c42feffc
RneFreeAlphabet.SmallLetters|RneFree.run2._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|7d8624cfb64d243b8a78f14f6257ea07
RneFreeAlphabet.SmallLetters|RneFree.run2|theorem|semireducible|[]|propext+Quot.sound|e61381754f8f713410576747bf3b2684
RneFreeAlphabet.SmallLetters|RneFree.two._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|d91fb3ebff215eaae59b837978da87ff
RneFreeAlphabet.SmallLetters|RneFree.two._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|5a7583a4efe86507c84887cd3561a116
RneFreeAlphabet.SmallLetters|RneFree.two._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|b2d53c1d3d08ecf929040b761589b9fb
RneFreeAlphabet.SmallLetters|RneFree.two._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|51759f6e1fa8a2b20b29dd36c29b05fa
RneFreeAlphabet.SmallLetters|RneFree.two|theorem|semireducible|[]|propext+Quot.sound|bbcbb4f922f75e086a5a023073ebbdcc
RneFreeAlphabet.Transfer|RneFree.Legal|def:regular12:safe|semireducible|[]|none|dc7488a5593de47662733e9377da15ef
RneFreeAlphabet.Transfer|RneFree.Mode._sizeOf_1|def:abbrev:safe|semireducible|[]|none|382ef1d115e8809ef080d14fc4c3569f
RneFreeAlphabet.Transfer|RneFree.Mode._sizeOf_inst|def:abbrev:safe|instanceReducible|[]|none|84f03a1ec696c0d47cebb1fb40dc69ed
RneFreeAlphabet.Transfer|RneFree.Mode.casesOn|def:abbrev:safe|reducible|[u]|none|1a72bcaa3063d020bde69543df9480f7
RneFreeAlphabet.Transfer|RneFree.Mode.ctorElimType|def:abbrev:safe|reducible|[u]|none|142338724037270fcdfd5659e081bb67
RneFreeAlphabet.Transfer|RneFree.Mode.ctorElim|def:abbrev:safe|reducible|[u]|none|83ab0bffed7e39a826f94753259175fc
RneFreeAlphabet.Transfer|RneFree.Mode.ctorIdx._impl|def:opaque:unsafe|semireducible|[]|none|67be05460ea3ea817b21518bf8f7e087
RneFreeAlphabet.Transfer|RneFree.Mode.ctorIdx|def:regular1:safe|semireducible|[]|none|98ba64a60800622dc2789c16b61dbf47
RneFreeAlphabet.Transfer|RneFree.Mode.down.elim|def:abbrev:safe|reducible|[u]|none|78a1fbef2622c866b8f3e2956e7acfef
RneFreeAlphabet.Transfer|RneFree.Mode.down.sizeOf_spec|theorem|semireducible|[]|none|68d9c9974e870f81cade420d14683a4e
RneFreeAlphabet.Transfer|RneFree.Mode.down|constructor:RneFree.Mode:2:0:0:false|semireducible|[]|none|9e25d7585807cefdd63680b531487821
RneFreeAlphabet.Transfer|RneFree.Mode.flat.elim|def:abbrev:safe|reducible|[u]|none|ca1d0aacf7622e17a94c1aabf465d3c5
RneFreeAlphabet.Transfer|RneFree.Mode.flat.sizeOf_spec|theorem|semireducible|[]|none|fc9ddcee55fe26bb7c66fdb72236eaa3
RneFreeAlphabet.Transfer|RneFree.Mode.flat|constructor:RneFree.Mode:0:0:0:false|semireducible|[]|none|9e25d7585807cefdd63680b531487821
RneFreeAlphabet.Transfer|RneFree.Mode.noConfusionType|def:abbrev:safe|reducible|[v]|none|7054e7e734e1602d87299a2256b194e8
RneFreeAlphabet.Transfer|RneFree.Mode.noConfusion|def:abbrev:safe|reducible|[v]|none|3e348a5666002181119ddba7450dfb31
RneFreeAlphabet.Transfer|RneFree.Mode.ofNat_ctorIdx|theorem|semireducible|[]|none|457a133a043ff33f28149f2f17c102cc
RneFreeAlphabet.Transfer|RneFree.Mode.ofNat|def:abbrev:safe|semireducible|[]|none|85a40f35cd878e84306792855741f38d
RneFreeAlphabet.Transfer|RneFree.Mode.recOn|def:abbrev:safe|reducible|[u]|none|1a72bcaa3063d020bde69543df9480f7
RneFreeAlphabet.Transfer|RneFree.Mode.rec|recursor:0:0:1:3:false:false|semireducible|[u]|none|01e31e32d7005420ed1fd369ccaf1bec
RneFreeAlphabet.Transfer|RneFree.Mode.up.elim|def:abbrev:safe|reducible|[u]|none|b585ef25de99a1042ec618e88f3a510d
RneFreeAlphabet.Transfer|RneFree.Mode.up.sizeOf_spec|theorem|semireducible|[]|none|cff186c9b94648e9f87247c029bdad43
RneFreeAlphabet.Transfer|RneFree.Mode.up|constructor:RneFree.Mode:1:0:0:false|semireducible|[]|none|9e25d7585807cefdd63680b531487821
RneFreeAlphabet.Transfer|RneFree.Mode|inductive:0:0:false:false:0:false:[RneFree.Mode.flat, RneFree.Mode.up, RneFree.Mode.down]|semireducible|[]|none|e0f15fb5079f608a792d294b6478737a
RneFreeAlphabet.Transfer|RneFree.R_cases._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|ad6090bdeb68dcc71b7af6ec20e93999
RneFreeAlphabet.Transfer|RneFree.R_cases._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|31d515d99e9d8e1ca7c3ab2c5cb9e8d4
RneFreeAlphabet.Transfer|RneFree.R_cases._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|cabdf61bd53c8a5e992f4570f816dba7
RneFreeAlphabet.Transfer|RneFree.R_cases._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|fea88d8cc5cc7a7a78087aa8996ea948
RneFreeAlphabet.Transfer|RneFree.R_cases|theorem|semireducible|[]|propext+Quot.sound|951711ec739370a79328abbe82ec0190
RneFreeAlphabet.Transfer|RneFree.R_even._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|078d841dc5f8183c7aa93ead5388307b
RneFreeAlphabet.Transfer|RneFree.R_even._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|6bb9f8c2262586b68cc26cd48550f286
RneFreeAlphabet.Transfer|RneFree.R_even|theorem|semireducible|[]|propext+Quot.sound|a1296edeb6e77902559b785746e10dde
RneFreeAlphabet.Transfer|RneFree.R_nonpos._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|a8a5b328577017706ec80ef29ed104da
RneFreeAlphabet.Transfer|RneFree.R_nonpos._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|fd55012533a74e0013f34b29ad8711ee
RneFreeAlphabet.Transfer|RneFree.R_nonpos._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|4c6bc30069613e458f9fba7a437c33f5
RneFreeAlphabet.Transfer|RneFree.R_nonpos._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|d6e63c848217dbfd5338f151180727aa
RneFreeAlphabet.Transfer|RneFree.R_nonpos|theorem|semireducible|[]|propext+Quot.sound|1d34ccbecec19ff693e24c6da770cebd
RneFreeAlphabet.Transfer|RneFree.R|def:regular12:safe|semireducible|[]|none|eedc5836324c1d00580308a8940b8e5c
RneFreeAlphabet.Transfer|RneFree.SameOn|def:regular14:safe|semireducible|[]|none|a465ec5b97c8a8d3b34797a2cb9ced41
RneFreeAlphabet.Transfer|RneFree.Same|def:regular14:safe|semireducible|[]|none|2b6ff0dd5c33ba65dc2e516714e54627
RneFreeAlphabet.Transfer|RneFree.Sig|def:regular11:safe|semireducible|[]|none|e0419a91c316ede9f2ff6e4f1a5d8409
RneFreeAlphabet.Transfer|RneFree.adv.eq_1|theorem|semireducible|[]|none|363eafd6fda62e46d6835af1286b99d4
RneFreeAlphabet.Transfer|RneFree.adv.eq_2|theorem|semireducible|[]|none|e9dceb96ef8b8b0d4e846463bfc7b825
RneFreeAlphabet.Transfer|RneFree.adv.eq_3|theorem|semireducible|[]|none|f91dd499e26cb86b80d7e0cad3ababec
RneFreeAlphabet.Transfer|RneFree.adv.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|52099d07f1aa959b201928aa4bba05df
RneFreeAlphabet.Transfer|RneFree.adv|def:regular9:safe|semireducible|[]|none|e7448d757a5ab4d5537f532a61ca91cd
RneFreeAlphabet.Transfer|RneFree.dig_cases|theorem|semireducible|[]|none|0ac4b8c3fa97913531eabe24f4da7706
RneFreeAlphabet.Transfer|RneFree.dig_eq._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|fd6c4b18118771ee34ddbc295b20537e
RneFreeAlphabet.Transfer|RneFree.dig_eq._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|5383afca11bd5a81576328ab306ef6ce
RneFreeAlphabet.Transfer|RneFree.dig_eq._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|a8238326845360d9d64b4936a1904c58
RneFreeAlphabet.Transfer|RneFree.dig_eq|theorem|semireducible|[]|propext+Quot.sound|51bc476b37325aee021ca606db01085d
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|666dc0b05ff7017ad5c7a5697f203e97
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|ce48bfe97d5563e8c200b8b30aa8dd04
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|fb2df6e14ef4f405b0146d0253195120
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|8547594936b1676cc88e05db725fa399
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|b34ce416ca3c88a5dc3ed6963c330d8c
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|d66fb8e58361f3f4f265839a83dd51fd
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|93770071f3d1d93454839f46e3aec506
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|0fa9062a3c64e968053488660a154f84
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|90632e77fce8dd137db9bb437c45a766
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|2c5263b65e086d4da2ca09b0f8528629
RneFreeAlphabet.Transfer|RneFree.digits._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|8685fce86d42f10b3708c71d2ce7c6d3
RneFreeAlphabet.Transfer|RneFree.digits|theorem|semireducible|[]|propext+Quot.sound|c7716aff4797f9167c26f90184cec841
RneFreeAlphabet.Transfer|RneFree.dig|def:regular4:safe|semireducible|[]|none|f2da39ec528b386e37a27420243fb0ab
RneFreeAlphabet.Transfer|RneFree.ex._f|def:abbrev:safe|reducible|[]|none|eebb0e1ef2bcb161e699d57d9175f386
RneFreeAlphabet.Transfer|RneFree.ex._sunfold|def:regular11:safe|semireducible|[]|none|35401862a7134bc4788a3e1574d4ec71
RneFreeAlphabet.Transfer|RneFree.ex._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|89f184f060b1cd2248ff31b0b4060dae
RneFreeAlphabet.Transfer|RneFree.ex.eq_1|theorem|semireducible|[]|none|f1071eadf927b1cda0f525bc18b701db
RneFreeAlphabet.Transfer|RneFree.ex.eq_2|theorem|semireducible|[]|none|ef491102a2a2f3376f81483839577d6e
RneFreeAlphabet.Transfer|RneFree.ex_app|theorem|semireducible|[]|propext|6790eaceb1de236ff2278d93bc708d4c
RneFreeAlphabet.Transfer|RneFree.ex|def:regular10:safe|semireducible|[]|none|f089c2897bfb9795421ac0684e86a17e
RneFreeAlphabet.Transfer|RneFree.gain.eq_1|theorem|semireducible|[]|none|0bcc2d6f7ef35ff5b38e68bc5e5201aa
RneFreeAlphabet.Transfer|RneFree.gain.eq_2|theorem|semireducible|[]|none|525e1238e3d339ce51ea025be0576f74
RneFreeAlphabet.Transfer|RneFree.gain.eq_3|theorem|semireducible|[]|none|cc5feae37a1990ceadceb2de46664dcd
RneFreeAlphabet.Transfer|RneFree.gain|def:regular11:safe|semireducible|[]|none|436b9e1319f2c82bf36755fe90715059
RneFreeAlphabet.Transfer|RneFree.instDecidableEqMode._proof_1|theorem|semireducible|[]|none|780a029caf980b5442b2259ba060d296
RneFreeAlphabet.Transfer|RneFree.instDecidableEqMode._proof_2|theorem|semireducible|[]|none|7b200ab6e281d35b8ab57cdeacf983a2
RneFreeAlphabet.Transfer|RneFree.instDecidableEqMode|def:regular4:safe|instanceReducible|[]|none|297a563f32a26a1eb317780458f8a812
RneFreeAlphabet.Transfer|RneFree.m4._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c8f4a3d9da85e0f95eea4350c230ef27
RneFreeAlphabet.Transfer|RneFree.m4|theorem|semireducible|[]|propext+Quot.sound|fc5ab62128bf184ad1d2a725b06d0f17
RneFreeAlphabet.Transfer|RneFree.orb.eq_1|theorem|semireducible|[]|none|076e58511ebccbcb9ba7ecefabd94198
RneFreeAlphabet.Transfer|RneFree.orb.eq_2|theorem|semireducible|[]|none|28819278cb0ab9ea6ff7dbedc858f1b3
RneFreeAlphabet.Transfer|RneFree.orb.eq_3|theorem|semireducible|[]|none|3fbf8dde64c2b4227d683c7db3a526c4
RneFreeAlphabet.Transfer|RneFree.orb.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|c72739b2347dfdfb88d0b68b7897c72b
RneFreeAlphabet.Transfer|RneFree.orb|def:regular9:safe|semireducible|[]|none|20799e77175c2be671c26395281aabbf
RneFreeAlphabet.Transfer|RneFree.rst._f|def:abbrev:safe|reducible|[]|none|ced0197974e1b3bf6c1d5b3d0bebbac7
RneFreeAlphabet.Transfer|RneFree.rst._sunfold|def:regular11:safe|semireducible|[]|none|c22fba30d62e229d4abf68302255658f
RneFreeAlphabet.Transfer|RneFree.rst._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|14e92c403d96a24286e27f2e8cc286e4
RneFreeAlphabet.Transfer|RneFree.rst.eq_1|theorem|semireducible|[]|none|074ec600dec04471489dda235db45531
RneFreeAlphabet.Transfer|RneFree.rst.eq_2|theorem|semireducible|[]|none|16418ed4fb72f51016e087914acd5152
RneFreeAlphabet.Transfer|RneFree.rst.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|51ca2f45ef80725b9fa9f285ef9df0ce
RneFreeAlphabet.Transfer|RneFree.rst_cons_ge._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|f55e85da3dfcf6a528e82366e749be9e
RneFreeAlphabet.Transfer|RneFree.rst_cons_ge|theorem|semireducible|[]|propext+Quot.sound|b89b8ecb9d7dbb25ef775796c3bc676d
RneFreeAlphabet.Transfer|RneFree.rst_cons_lt|theorem|semireducible|[]|propext|b6423132dd81a8bed0ef28b7e581d29f
RneFreeAlphabet.Transfer|RneFree.rst_ge|theorem|semireducible|[]|propext+Quot.sound|471873a1c17736deb2afa1876c99ca42
RneFreeAlphabet.Transfer|RneFree.rst_le._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|4f0576916e809679e72713106c28552c
RneFreeAlphabet.Transfer|RneFree.rst_le._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|9a7e14eb526f5ad06ed5c884acbe1372
RneFreeAlphabet.Transfer|RneFree.rst_le._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|02c6086339edd498a9c6a618c5669ea6
RneFreeAlphabet.Transfer|RneFree.rst_le|theorem|semireducible|[]|propext+Quot.sound|69fad915ef6c27610280e82dc61e385f
RneFreeAlphabet.Transfer|RneFree.rst_lt._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|690ef8563bbbb2ef064adecec2488417
RneFreeAlphabet.Transfer|RneFree.rst_lt._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|67feedafb1d1a43c0957e85743bd63cb
RneFreeAlphabet.Transfer|RneFree.rst_lt|theorem|semireducible|[]|propext+Quot.sound|9ae70ef4372fc36498bb6359327f4aad
RneFreeAlphabet.Transfer|RneFree.rst|def:regular10:safe|semireducible|[]|none|779c9e42dc60b4f4a49abef32b116295
RneFreeAlphabet.Transfer|RneFree.run._f|def:abbrev:safe|reducible|[]|none|1a61085e581cbeeb13466209ff026dbf
RneFreeAlphabet.Transfer|RneFree.run._sunfold|def:regular14:safe|semireducible|[]|none|0472ef3199813aef61da7a4c397f30e8
RneFreeAlphabet.Transfer|RneFree.run._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|35800fb0926d780a35f0ce98cf565b96
RneFreeAlphabet.Transfer|RneFree.run.eq_1|theorem|semireducible|[]|none|55c25a7db2b0c3fe126bc70167031de4
RneFreeAlphabet.Transfer|RneFree.run.eq_2|theorem|semireducible|[]|none|74c66190d309916fc9b89d1545ed5c40
RneFreeAlphabet.Transfer|RneFree.run.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|7e721129d0b9452a27c9980851e4e621
RneFreeAlphabet.Transfer|RneFree.run_low._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|788233ed22bbf21a81c4e98b95b4ee66
RneFreeAlphabet.Transfer|RneFree.run_low._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|6489c476dadc771953e336b086d4b4db
RneFreeAlphabet.Transfer|RneFree.run_low._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|f8550400ede2f94e0b04a6df78e7d2ed
RneFreeAlphabet.Transfer|RneFree.run_low|theorem|semireducible|[]|propext+Quot.sound|b8578020edd4da4e461ba5459253f5d2
RneFreeAlphabet.Transfer|RneFree.run|def:regular13:safe|semireducible|[]|none|b528180b4e4d41a4c06741f44ef628c4
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|e587ceffee35eddc2c37819b7737f286
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|f03196ae0b6912c50e873ca3aaee1dee
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|d8f4b6c29a599a7a988c6ea5bcf52023
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|4f38579fae3a568fe23e5f43c41e33e7
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|edc15f652667169ec4b9227127efc05c
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|3fc37334641e250bd31ecb9b0c0406bb
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|11feb2da590028166b52f32d87f48d16
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|a3e15f92025f71168c8f96607ea92c45
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|c119101561f5d8862b0e710f264c93af
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|2f558889df5142c4f819fec6ea68ae3d
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|7afb578d9b89b4a6263409888c47c7fa
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|b3d74a350c113ab73d0f51c609face19
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|46be996f4dc9c2dee6ba4f7ff18c710d
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|f6d111332623b5b49a95fac465c3671a
RneFreeAlphabet.Transfer|RneFree.same_of_sig._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|bcc38867427563e7166da1a6a31f2473
RneFreeAlphabet.Transfer|RneFree.same_of_sig|theorem|semireducible|[]|propext+Quot.sound|dae7744e1b648c6ecfd440c1f6134ae3
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|475a280d2f1777d30842e0800c2634da
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|994fb71cf9a6c12be6c38a8519d56311
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|d69f886161f68956c0572e66f13b04b7
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|5a40bada6ebab2538f6ee03405d42402
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|6495d4253d76ff6772402705eb24a96a
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|32f257fb23abc8c86072bdf22a4f1ab1
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|deb3f529eda29170b2e45203aef34ad3
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8fe1087835e8094d56483a6383a25772
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|9f9cba23db8ee0a4fc3bc73d395750ff
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|43fd4b14dd75f59ed3d1b404f073ffe0
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|37ac647473e94320c85a1b0f89418a80
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|6470a49178627f7ba334e30aa5591d80
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|6f8217d3777d9530fe5e94d5e1980d15
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|ac67143fc3640c3f7decc00ffae8b71f
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|36c4970b5cdb5785e6eef9727c1a23e2
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|a27d1a6d48e69318151f73d1237ee9c8
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|d98f4b7ff09edf4fee1766ee7fa3a26d
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|f9c1aca6fd997a6af5c6c773c5d3a545
RneFreeAlphabet.Transfer|RneFree.sig_of_same._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|d1d8382b1021a05a9418643233fe108d
RneFreeAlphabet.Transfer|RneFree.sig_of_same|theorem|semireducible|[]|propext+Quot.sound|a1b41b9231b42555e687ebb4c87cf892
RneFreeAlphabet.Transfer|RneFree.tot._f|def:abbrev:safe|reducible|[]|none|cfc182dccc64ce84c847af68316af839
RneFreeAlphabet.Transfer|RneFree.tot._sunfold|def:regular4:safe|semireducible|[]|none|7e9a21e675076ac4f287e9cdd11e05f2
RneFreeAlphabet.Transfer|RneFree.tot._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|6de5c8ef4622a58042053aa2aa7d52e7
RneFreeAlphabet.Transfer|RneFree.tot.eq_1|theorem|semireducible|[]|none|c319449404d8e3dc443d4d4fbc76af07
RneFreeAlphabet.Transfer|RneFree.tot.eq_2|theorem|semireducible|[]|none|417aa7f6d1095783c0da292267d14ff7
RneFreeAlphabet.Transfer|RneFree.tot.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|cc8f4a93c725aa72276ee689086bc615
RneFreeAlphabet.Transfer|RneFree.tot_app._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|89e2cca8be57437eda1998167e3e05d1
RneFreeAlphabet.Transfer|RneFree.tot_app|theorem|semireducible|[]|propext+Quot.sound|091170c3bad2feae82323caba3bdf79d
RneFreeAlphabet.Transfer|RneFree.tot_rev._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|a96c248eaa33bc1fde1e2f09b85a2a5e
RneFreeAlphabet.Transfer|RneFree.tot_rev|theorem|semireducible|[]|propext+Quot.sound|a0b6ea51b318c4b7775fa9eb384017c2
RneFreeAlphabet.Transfer|RneFree.tot|def:regular3:safe|semireducible|[]|none|8db530f2ecb245f87fb3245968967691
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|ac3781268107fb2c6df0791c7e41bc48
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|9db974565b95fae7267d592cadfdb92b
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|a7c1d6c4a77c65fbc5af54a17c60ed78
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|0344d53ad56bb90b1bf62bdc83924cfc
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|39d407475bbce872bf5d2b0101ef1f50
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|2687ef1e1c22e82f0409aa85c0426886
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|849b2563d04c57b21782d8226a246653
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|bc1fd0f61250ab2cb7e5663ec346c9af
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|1b520b92301580b0792f7f0064f3d0e7
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|1727db576364ab12fd1ba798c8f1f018
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|8078d2e28582b29114da92dc0b40d7e3
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|ee82f726d43e405d63b6e74cf6d8843d
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|83fca683940f85ccf8a9df034a0a5907
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|d7f3cac7144d9f72e26ed9f2ee0fd519
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|bd44790cdc3f5bca11c67b5f5bc26936
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|7dc4932692de29a1781036aac4861a75
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|bb53d627783df86ba77f21811f2275ec
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|5d4459f80cc018040a5dd34938ae86d1
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|c5a4074d37d250f0262e2abe5723ceef
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|8b6386c4be5ec8841f7eee6a47af4533
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|c5bafdfd7b98ea9770b408e56482c5d4
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|fb38128b2bf2ebd1e10c4f5ad7615f8a
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|cf5f7ee8c5f67007f20c8581e1132882
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_31|theorem|semireducible|[]|propext+Quot.sound|3829090dc161bde46e2cac0750e12e75
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_32|theorem|semireducible|[]|propext+Quot.sound|5fe0822ef6af35889a8d5169750da878
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_33|theorem|semireducible|[]|propext+Quot.sound|e32cfc92794da35b1dafcd700429da18
RneFreeAlphabet.Transfer|RneFree.transition._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|6c26120841e85587963ff04d642cd020
RneFreeAlphabet.Transfer|RneFree.transition|theorem|semireducible|[]|propext+Quot.sound|16d181275ac56fe3e0467c858e3469e4
RneFreeAlphabet.Transfer|RneFree.upper._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|75c5cfa25b21ec0ad2acca706f89d054
RneFreeAlphabet.Transfer|RneFree.upper._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|7a50ed395fea67e2f0073b9e3e744160
RneFreeAlphabet.Transfer|RneFree.upper._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|57c8bfbf5575a507812e265e7f89fcb2
RneFreeAlphabet.Transfer|RneFree.upper|theorem|semireducible|[]|propext+Quot.sound|83f61132a24c32ba91573c36ef198535
RneFreeAlphabet.Upward|RneFree.Free|def:regular15:safe|semireducible|[]|none|699bafff565178debde90dbb89c5424e
RneFreeAlphabet.Upward|RneFree.Pattern.mono|theorem|semireducible|[]|none|845f67d1fa74a0ea74488e999201e35f
RneFreeAlphabet.Upward|RneFree.R_legal._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4c9b3f7a2ce1af375e15805fe2274ccd
RneFreeAlphabet.Upward|RneFree.R_legal|theorem|semireducible|[]|propext+Quot.sound|8c5a2185303a768abeb893ea6b86f6ea
RneFreeAlphabet.Upward|RneFree.app_split._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|a096f20deb0298b5384d817e187ac33a
RneFreeAlphabet.Upward|RneFree.app_split._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|2c872700ba98fa8b9968f8439aa00523
RneFreeAlphabet.Upward|RneFree.app_split._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|67ea4ec6368a6d63cba74ce8a14364fd
RneFreeAlphabet.Upward|RneFree.app_split|theorem|semireducible|[]|propext+Quot.sound|b61c39510e149da73e072e5b4f4b7d94
RneFreeAlphabet.Upward|RneFree.equal_length_collision|theorem|semireducible|[]|propext+Quot.sound|9b42c9633d7c35e3428ae0b4a1f4838d
RneFreeAlphabet.Upward|RneFree.fl_spec._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|286e352d3686ff7d3c701627467fb350
RneFreeAlphabet.Upward|RneFree.fl_spec._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|bd2fa23b0699939f31b2c38068ea61f4
RneFreeAlphabet.Upward|RneFree.fl_spec._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|8af26ab167d1abea7151076ea213b5fa
RneFreeAlphabet.Upward|RneFree.fl_spec._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|14392d81f8d9a789ac613e61ccd97c00
RneFreeAlphabet.Upward|RneFree.fl_spec|theorem|semireducible|[]|propext+Quot.sound|facac031669b18961606fd5d52732749
RneFreeAlphabet.Upward|RneFree.fl|def:regular12:safe|semireducible|[]|none|5b3ae7b7298d6cbbdf1392057643a6d9
RneFreeAlphabet.Upward|RneFree.four_letter_obstruction|theorem|semireducible|[]|propext|a29afdd49d97da7ffa43f1460656cccd
RneFreeAlphabet.Upward|RneFree.fp32_witness._proof_1_1|theorem|semireducible|[]|none|18a0ecae593202192c4f1049db3ff827
RneFreeAlphabet.Upward|RneFree.fp32_witness|theorem|semireducible|[]|none|18a0ecae593202192c4f1049db3ff827
RneFreeAlphabet.Upward|RneFree.free_iff_equal_length|theorem|semireducible|[]|propext+Quot.sound|526f6f3fc97633e0231a0fd5fe454ead
RneFreeAlphabet.Upward|RneFree.free_iff_no_pattern._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4ceb618dd91ab9cdc2f82db6df0d8b1b
RneFreeAlphabet.Upward|RneFree.free_iff_no_pattern._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|c98226557a8bc5daeb42349186426b41
RneFreeAlphabet.Upward|RneFree.free_iff_no_pattern|theorem|semireducible|[]|propext+Quot.sound|b2c3483ed27f935ad44ad1445e20febe
RneFreeAlphabet.Upward|RneFree.message_injective|theorem|semireducible|[]|propext+Quot.sound|54bdfa2eb489b315c114eb78d38bb672
RneFreeAlphabet.Upward|RneFree.run_app|theorem|semireducible|[]|none|0f6603f776fb4ab8c96768e383ff703e
RneFreeAlphabet.Upward|RneFree.run_legal|theorem|semireducible|[]|propext+Quot.sound|0d78927e072e9d3022aedf33cf7858f5
RneFreeAlphabet.Upward|RneFree.same_tot._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|e03fe86b80798114d476a96d1294ed92
RneFreeAlphabet.Upward|RneFree.same_tot._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|654ac659d5d415431c3512c1b89dddf1
RneFreeAlphabet.Upward|RneFree.same_tot._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|e8bfec43f476edc27c54a9231c334140
RneFreeAlphabet.Upward|RneFree.same_tot._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|f11c90d37ce8059238d98713738b7506
RneFreeAlphabet.Upward|RneFree.same_tot|theorem|semireducible|[]|propext+Quot.sound|9067780a0f83e543ef8790c891915e92
RneFreeAlphabet.Upward|RneFree.serial._f|def:abbrev:safe|reducible|[]|none|c59575619f349299dfd45cdaa97577b4
RneFreeAlphabet.Upward|RneFree.serial._sunfold|def:regular14:safe|semireducible|[]|none|2585558f76239101c7de7ae547c3d364
RneFreeAlphabet.Upward|RneFree.serial._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|788261fdf10f1ef0c37d8866d5db442a
RneFreeAlphabet.Upward|RneFree.serial.eq_1|theorem|semireducible|[]|none|e0051e9dcf107fd676f7fc2348902126
RneFreeAlphabet.Upward|RneFree.serial.eq_2|theorem|semireducible|[]|none|c1f1288e954774d2a5aee8caf7814f74
RneFreeAlphabet.Upward|RneFree.serial.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|7e721129d0b9452a27c9980851e4e621
RneFreeAlphabet.Upward|RneFree.serial_eq_run._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|ec5959a12489296a74bf30603551cd61
RneFreeAlphabet.Upward|RneFree.serial_eq_run|theorem|semireducible|[]|propext+Quot.sound|b2bb488b61ceb43326b66d11ccf87189
RneFreeAlphabet.Upward|RneFree.serial|def:regular13:safe|semireducible|[]|none|15fe59c2b1ce881ddcb6ebb7d213428e
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|0730b1f6e3ef6273b86daade4c82725c
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|46bba4bc381d1028a8544620a14f7e15
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|f00f094a34a6b7df3d0735582d4a8ecc
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|6f996f50810655277a248d8ff5ddec50
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|e70802363010b8cc1a3b1572939d0d2f
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|fa4934349b10b0afbcbcfb4aa6affa7e
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|39ad5b587af8eea211965e2328e7b149
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_17|theorem|semireducible|[]|propext+Quot.sound|230a20788ad3f89fd1933cd0fde5dfd2
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_18|theorem|semireducible|[]|propext+Quot.sound|1b208cb4de8ff47e4694cad497bedad3
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_19|theorem|semireducible|[]|propext+Quot.sound|187acefa125f2d652e0e4056c8352e20
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|449a0a8f85b2f7e77c92f563ded9fe79
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_20|theorem|semireducible|[]|propext+Quot.sound|9bed9a0a8dd26e41086d9923205a8c6c
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_21|theorem|semireducible|[]|propext+Quot.sound|fd1d77ba9fab8b554249c5fa7a4bb74f
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_22|theorem|semireducible|[]|propext+Quot.sound|b498885b0089030ea4abc5e37dcb3ed2
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_23|theorem|semireducible|[]|propext+Quot.sound|ca6d0cddd900d3f042875fba5f69f555
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_24|theorem|semireducible|[]|propext+Quot.sound|9cc991e4fa67e5693efd73bd0c7ecc35
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_25|theorem|semireducible|[]|propext+Quot.sound|7afc7a5a29fd05739ece86f25fc541d5
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_26|theorem|semireducible|[]|propext+Quot.sound|b8a6b628400c26050c065d163d91113c
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_27|theorem|semireducible|[]|propext+Quot.sound|6eb395838065db6f085b304f7dbe8663
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_28|theorem|semireducible|[]|propext+Quot.sound|f32892dd8634c0e3e68888ebd0023ded
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_29|theorem|semireducible|[]|propext+Quot.sound|84205128060073de6c7e53f2f3d2c44a
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|b5bd65a66575257cc60b224da95239be
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_30|theorem|semireducible|[]|propext+Quot.sound|fc27f168ecf870c5af8b15145f1f9877
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|1ea5b7f1e9f50c1c912648a296f72f90
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|f698fd6be9bb2d4e2f5946eabf4dc836
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|982c6844139bec8f50a00cdde5f5e63b
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|15ce226a19bf6f155800e7bbf834c81f
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|ee92b34c21743f5417a0ecf46e96d92a
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|03fd41296b3bb72cbb299d7b60b8a5af
RneFreeAlphabet.Upward|RneFree.sig_inj._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|a73dc2664e183361a51177fa8b8b3dd5
RneFreeAlphabet.Upward|RneFree.sig_inj|theorem|semireducible|[]|propext+Quot.sound|0fe06165e6ed9116f927a43aa462d460
RneFreeAlphabet.Upward|RneFree.window_recovers|theorem|semireducible|[]|propext+Quot.sound|49d6b4b1513d0636e6c0a7c717427ad6
RneFreeAlphabet.Window|RneFree.Four|def:regular2:safe|semireducible|[]|none|31a34b7d54c6511483558289ce6c922b
RneFreeAlphabet.Window|RneFree.Safe._f|def:abbrev:safe|reducible|[]|none|2ee399a244c5f8911f15c608617303d5
RneFreeAlphabet.Window|RneFree.Safe._sunfold|def:regular15:safe|semireducible|[]|none|a0321ca3ee09175e156f00fff6bee079
RneFreeAlphabet.Window|RneFree.Safe._unsafe_rec|def:opaque:unsafe|semireducible|[]|none|d1896ab5628472a8446d7d21fefc9591
RneFreeAlphabet.Window|RneFree.Safe.match_1|def:abbrev:safe|instanceReducible|[u_1]|none|7e721129d0b9452a27c9980851e4e621
RneFreeAlphabet.Window|RneFree.Safe|def:regular14:safe|semireducible|[]|none|9f7c19cb880b6e7bb8e1fde267fd771b
RneFreeAlphabet.Window|RneFree.Window|def:regular14:safe|semireducible|[]|none|194dddf359d5e589aa7303e221b000f1
RneFreeAlphabet.Window|RneFree.fixed_injective|theorem|semireducible|[]|propext+Quot.sound|ae829338db67d9ea1723758bb7c89105
RneFreeAlphabet.Window|RneFree.four_collision._proof_1_1|theorem|semireducible|[]|none|660b585f3bd4b02dc777220c3a3bb093
RneFreeAlphabet.Window|RneFree.four_collision|theorem|semireducible|[]|propext+Quot.sound|73671dbfef376abb7e7eff204d7d3e77
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_10|theorem|semireducible|[]|propext+Quot.sound|e29f9088ab044fcdc659356be1838cb1
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_11|theorem|semireducible|[]|propext+Quot.sound|ad4e5ace9adf9c6f2e38e6fd0d3d66b4
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_12|theorem|semireducible|[]|propext+Quot.sound|b1d47d137faeb2e844bcb8de4ef56cae
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_13|theorem|semireducible|[]|propext+Quot.sound|c19e0a91d0c4b64170a8f8aa54ff15ac
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_14|theorem|semireducible|[]|propext+Quot.sound|bedb2b02969005879d04c872d949d6b7
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_15|theorem|semireducible|[]|propext+Quot.sound|20c5f8a982bcb1c2fe4eba41e9489ab3
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_16|theorem|semireducible|[]|propext+Quot.sound|2d8759196a6ba097b1dd2de780902d3a
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|66bbb739333cedaee22ca131a93988f8
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|09137d3e635099b55ae6f82e97e59f76
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|73475559649e0f691e2827b53ab30092
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|2216ceb7990238943a70066e83e06ce2
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|a089bb8456f9bd669d32df65b73e2eac
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_6|theorem|semireducible|[]|propext+Quot.sound|276eb91c80cb23b99fd82e55a43adb26
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_7|theorem|semireducible|[]|propext+Quot.sound|97cb72b69cff1929efa8f4a4438ae0e4
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_8|theorem|semireducible|[]|propext+Quot.sound|658c9f66135806cae589728ad4dd953f
RneFreeAlphabet.Window|RneFree.proper_free._proof_1_9|theorem|semireducible|[]|propext+Quot.sound|d33a2cf3262f9811f6bca840653c1e91
RneFreeAlphabet.Window|RneFree.proper_free|theorem|semireducible|[]|propext+Quot.sound|558c8591b7e28c7b61442cac144c2685
RneFreeAlphabet.Window|RneFree.safe._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|5ea721b71f0f47425d40f2fd9bc69787
RneFreeAlphabet.Window|RneFree.safe._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|a0adcc9e18d2b063c4182965bb7f8299
RneFreeAlphabet.Window|RneFree.safe._proof_1_3|theorem|semireducible|[]|propext+Quot.sound|7ffdadc34364fc5c5b425532ce11fd21
RneFreeAlphabet.Window|RneFree.safe._proof_1_4|theorem|semireducible|[]|propext+Quot.sound|a3e0fc1bc2841c913e751bae785c19e2
RneFreeAlphabet.Window|RneFree.safe._proof_1_5|theorem|semireducible|[]|propext+Quot.sound|0e298d1b5f1fdab2e4455e6f4b049252
RneFreeAlphabet.Window|RneFree.safe_window._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|4e3594fd402767eb36598568618ac67e
RneFreeAlphabet.Window|RneFree.safe_window._proof_1_2|theorem|semireducible|[]|propext+Quot.sound|a3dd68e20c425b921e987e3dbdb7225c
RneFreeAlphabet.Window|RneFree.safe_window|theorem|semireducible|[]|propext+Quot.sound|705f013c6460e236abc28335157ecc2b
RneFreeAlphabet.Window|RneFree.safe|theorem|semireducible|[]|propext+Quot.sound|b5d67478c3ecfea53c11d9066652896c
RneFreeAlphabet.Window|RneFree.window_iff._proof_1_1|theorem|semireducible|[]|propext+Quot.sound|c8c674b8160670df3d432e1d1920b797
RneFreeAlphabet.Window|RneFree.window_iff|theorem|semireducible|[]|propext+Quot.sound|7e87dbec79cd98124d025628775eda34
"

def dump : Bool := false

def fail {α : Type} (msg : String) : MetaM α := throwError "RNE_AUDIT_FAIL {msg}"

/-! ### Fingerprints. Two independent 64-bit rolling hashes over the full term, binder infos and universe levels
included, binder names ignored. They back up the written copies above and also reach generated constants. -/

structure FP where
  a : UInt64
  b : UInt64
  deriving BEq, Inhabited

def FP.start : FP := ⟨14695981039346656037, 7809847782465536322⟩
def FP.byte (h : FP) (x : UInt64) : FP :=
  let k : UInt64 := 1099511628211
  let m : UInt64 := 6364136223846793005
  let c : UInt64 := 11400714819323198485
  let s : UInt64 := 29
  ⟨(h.a ^^^ x) * k, ((h.b + x + c) * m) ^^^ (h.b >>> s)⟩
def FP.add (h : FP) (x : FP) : FP := ((h.byte x.a).byte x.b).byte (x.a >>> (32 : UInt64))
def FP.str (h : FP) (s : String) : FP := s.toUTF8.foldl (fun h c => h.byte c.toUInt64) (h.byte 1000003)
def FP.nat (h : FP) (n : Nat) : FP := h.str (toString n)

def hex64 (x : UInt64) : String :=
  let s := String.ofList (Nat.toDigits 16 x.toNat)
  "".pushn '0' (16 - s.length) ++ s
def FP.show (h : FP) : String := hex64 h.a ++ hex64 h.b

def binderTag : BinderInfo → UInt64
  | .default => 1 | .implicit => 2 | .strictImplicit => 3 | .instImplicit => 4

abbrev FpM := StateM (Std.HashMap Expr FP)

partial def fpExpr (e : Expr) : FpM FP := do
  if let some h := (← get).get? e then return h
  let s := FP.start
  let h ← match e with
    | .bvar i => pure ((s.byte 1).nat i)
    | .sort u => pure ((s.byte 2).str (toString u))
    | .const n us => pure (us.foldl (fun h u => h.str (toString u)) ((s.byte 3).str (toString n)))
    | .app f x => return ← memo e (((s.byte 4).add (← fpExpr f)).add (← fpExpr x))
    | .lam _ t b i => pure ((((s.byte 5).byte (binderTag i)).add (← fpExpr t)).add (← fpExpr b))
    | .forallE _ t b i => pure ((((s.byte 6).byte (binderTag i)).add (← fpExpr t)).add (← fpExpr b))
    | .letE _ t v b d => pure ((((s.byte (if d then 7 else 8)).add (← fpExpr t)).add (← fpExpr v)).add (← fpExpr b))
    | .lit (.natVal n) => pure ((s.byte 9).nat n)
    | .lit (.strVal v) => pure ((s.byte 10).str v)
    | .mdata _ x => return ← fpExpr x
    | .proj n i x => pure ((((s.byte 11).str (toString n)).nat i).add (← fpExpr x))
    | .fvar _ => pure (s.byte 12)
    | .mvar _ => pure (s.byte 13)
  memo e h
where memo (e : Expr) (h : FP) : FpM FP := do modify (·.insert e h); return h

def hintText : ReducibilityHints → String
  | .opaque => "opaque" | .abbrev => "abbrev" | .regular n => s!"regular{n}"

def statusText (s : ReducibilityStatus) : String :=
  (((toString (repr s)).splitOn ".").getLast?).getD "unknown"

/-- kind with every field that Lean stores next to the type and value -/
def kindText : ConstantInfo → String
  | .thmInfo _ => "theorem"
  | .defnInfo d => s!"def:{hintText d.hints}:{if d.safety == .safe then "safe" else "unsafe"}"
  | .inductInfo d => s!"inductive:{d.numParams}:{d.numIndices}:{d.isRec}:{d.isReflexive}:{d.numNested}:{d.isUnsafe}:{d.ctors}"
  | .ctorInfo d => s!"constructor:{d.induct}:{d.cidx}:{d.numParams}:{d.numFields}:{d.isUnsafe}"
  | .recInfo d => s!"recursor:{d.numParams}:{d.numIndices}:{d.numMotives}:{d.numMinors}:{d.k}:{d.isUnsafe}"
  | .axiomInfo _ => "axiom"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot"

def axiomText (axs : Array Name) : String :=
  if axs.isEmpty then "none" else "+".intercalate ((axs.qsort Name.lt).toList.map toString)

/-- One inventory line: module, name, kind, reducibility, universe parameters, axioms, fingerprint. -/
def describe (m n : Name) : StateRefT (Std.HashMap Expr FP) MetaM String := do
  let some ci := (← getEnv).find? n | fail s!"missing {n}"
  -- universe parameters are numbered, because Lean gives some of them generated names
  let plain := (List.range ci.levelParams.length).map fun i => Level.param (.num `u i)
  let run (e : Expr) : StateRefT (Std.HashMap Expr FP) MetaM FP := do
    let (h, s) := (fpExpr (e.instantiateLevelParams ci.levelParams plain)).run (← get)
    set s
    return h
  let mut h := FP.start.add (← run ci.type)
  match ci with
  | .defnInfo d => h := h.add (← run d.value)
  | .recInfo d => for r in d.rules do h := ((h.str (toString r.ctor)).nat r.nfields).add (← run r.rhs)
  | _ => pure ()
  let axs ← collectAxioms n
  return "|".intercalate [toString m, toString n, kindText ci, statusText (← getReducibilityStatus n),
    toString (ci.levelParams.map (·.eraseMacroScopes)), axiomText axs, h.show]

/-! ### Written copies -/

def expName (n : Name) : Name := n.replacePrefix `RneFree `RneFreeExpected

/-- Pairs still to be compared, and pairs already queued. -/
structure Queue where
  todo : Array (Name × Name) := #[]
  seen : Std.HashSet (Name × Name) := {}
  locked : Std.HashSet Name := {}

abbrev AuditM := StateRefT Queue MetaM

def push (a b : Name) : AuditM Unit := do
  unless (← get).seen.contains (a, b) do
    modify fun s => { s with todo := s.todo.push (a, b), seen := s.seen.insert (a, b) }

/-- Compare two constants met at the same position. Authored names must correspond exactly. Generated helpers may be
shared differently between files, so they are compared by content. -/
def eqConst (owned : Name → Bool) (a b : Name) : AuditM Bool := do
  if owned a then
    if b == expName a then push a b; return true
    if !owned b && a.isInternalDetail && b.isInternalDetail then push a b; return true
    return false
  return a == b

/-- Strict term equality: same shape, binder infos and universe levels. Only binder names are ignored. -/
partial def eqExprStrict (owned : Name → Bool) : Expr → Expr → AuditM Bool
  | .bvar i, .bvar j => return i == j
  | .sort u, .sort v => return u == v
  | .lit a, .lit b => return a == b
  | .const a us, .const b vs => do if us == vs then eqConst owned a b else return false
  | .app f x, .app g y => do if ← eqExprStrict owned f g then eqExprStrict owned x y else return false
  | .lam _ t b i, .lam _ t' b' i' => do
      if i == i' then if ← eqExprStrict owned t t' then return ← eqExprStrict owned b b'
      return false
  | .forallE _ t b i, .forallE _ t' b' i' => do
      if i == i' then if ← eqExprStrict owned t t' then return ← eqExprStrict owned b b'
      return false
  | .letE _ t v b d, .letE _ t' v' b' d' => do
      if d == d' then
        if ← eqExprStrict owned t t' then if ← eqExprStrict owned v v' then return ← eqExprStrict owned b b'
      return false
  | .proj s i x, .proj s' i' y => do
      if i == i' then if ← eqConst owned s s' then return ← eqExprStrict owned x y
      return false
  | .mdata _ x, y => eqExprStrict owned x y
  | x, .mdata _ y => eqExprStrict owned x y
  | _, _ => return false

def need (c : Bool) (msg : String) : AuditM Unit := do unless c do fail msg

def lockOne (owned : Name → Bool) (a b : Name) : AuditM Unit := do
  let env ← getEnv
  let some x := env.find? a | fail s!"missing {a}"
  let some y := env.find? b | fail s!"no written copy of {a}"
  need (x.levelParams.map (·.eraseMacroScopes) == y.levelParams.map (·.eraseMacroScopes)) s!"universe parameters of {a}"
  let lift (e : Expr) : Expr := e.instantiateLevelParams y.levelParams (x.levelParams.map Level.param)
  need (← eqExprStrict owned x.type (lift y.type)) s!"type of {a}"
  match x, y with
  | .defnInfo d, .defnInfo e =>
    need (hintText d.hints == hintText e.hints) s!"hints of {a}"
    need (d.safety == e.safety) s!"safety of {a}"
    need (← eqExprStrict owned d.value (lift e.value)) s!"value of {a}"
    need ((← getReducibilityStatus a) == (← getReducibilityStatus b)) s!"reducibility of {a}"
  | .thmInfo _, .thmInfo _ => pure ()
  | .inductInfo d, .inductInfo e =>
    need (d.numParams == e.numParams && d.numIndices == e.numIndices && d.isRec == e.isRec
      && d.isReflexive == e.isReflexive && d.numNested == e.numNested && d.isUnsafe == e.isUnsafe) s!"shape of {a}"
    need (d.all.map expName == e.all) s!"mutual block of {a}"
    need (d.ctors.map expName == e.ctors) s!"constructor names of {a}"
    for p in d.ctors.zip e.ctors do push p.1 p.2
    push (mkRecName a) (mkRecName b)
    need (isStructure env a == isStructure env b) s!"structure flag of {a}"
    if isStructure env a then
      need (getStructureFields env a == getStructureFields env b) s!"field names of {a}"
      for f in getStructureFields env a do
        let some p := getProjFnForField? env a f | fail s!"projection {f} of {a}"
        let some q := getProjFnForField? env b f | fail s!"copied projection {f} of {a}"
        need (q == expName p) s!"projection name {f} of {a}"
        push p q
  | .ctorInfo d, .ctorInfo e =>
    need (expName d.induct == e.induct && d.cidx == e.cidx && d.numParams == e.numParams && d.numFields == e.numFields)
      s!"constructor data of {a}"
    push d.induct e.induct
  | .recInfo d, .recInfo e =>
    need (d.numParams == e.numParams && d.numIndices == e.numIndices && d.numMotives == e.numMotives
      && d.numMinors == e.numMinors && d.k == e.k && d.rules.length == e.rules.length) s!"recursor data of {a}"
    for (r, s) in d.rules.zip e.rules do
      need (expName r.ctor == s.ctor && r.nfields == s.nfields) s!"recursor rule of {a}"
      need (← eqExprStrict owned r.rhs (lift s.rhs)) s!"recursor rule body of {a}"
  | _, _ => fail s!"kind of {a}"
  modify fun s => { s with locked := s.locked.insert a }

partial def drain (owned : Name → Bool) : AuditM Unit := do
  let s ← get
  match s.todo.back? with
  | none => return ()
  | some p =>
    set { s with todo := s.todo.pop }
    lockOne owned p.1 p.2
    drain owned

/-- The written copy of theorem `x` is the proposition `x_sig`. -/
def sigName : Name → Name
  | .str p s => expName (.str p (s ++ "_sig"))
  | n => n

/-! ### Metadata that lives outside the constants -/

def dropped (n : Name) : Bool :=
  [`Lean.declRangeExt, `Lean.docStringExt, `Lean.modPkgExt, `Lean.moduleDocExt, `Lean.extraModUses].any fun s =>
    match s with
    | .str _ l => (match n with | .str _ k => k == l | _ => false)
    | _ => false

/-- How many entries a module adds to each environment extension. Any extra attribute, simp lemma, instance, parser,
macro, extern or compiler replacement changes one of these counts. Doc comments and source positions are left out. -/
def metadataLine (m : Name) (d : ModuleData) : String := Id.run do
  let mut out : Array String := #[]
  for (n, es) in d.entries do
    if es.size != 0 && !dropped n then out := out.push s!"{n}:{es.size}"
  return s!"{m} " ++ " ".intercalate (out.qsort (· < ·)).toList

def attrChecks (owned : Array Name) : MetaM Unit := do
  let env ← getEnv
  for n in owned do
    if isExtern env n then fail s!"extern attribute on {n}"
    if (getExternAttrData? env n).isSome then fail s!"extern data on {n}"
    if let some r := Compiler.getImplementedBy? env n then
      unless replaced.contains (n, r) do fail s!"{n} is replaced at run time by {r}"
    if (getExportNameFor? env n).isSome then fail s!"export name on {n}"
    if isIOUnitInitFn env n || (getInitFnNameFor? env n).isSome then fail s!"initializer {n}"

/-- Instance registrations are not constants. Check what each module stores and the table that instance search uses. -/
def auditInstances (modules : Array Name) (owned : Name → Bool) : MetaM Unit := do
  let env ← getEnv
  let mods := env.header.moduleNames
  let mut stored : Array (Name × Nat × Array Nat) := #[]
  for i in [0:mods.size] do
    let m := mods[i]!
    if modules.contains m then
      for entry in instanceExtension.ext.getModuleEntries env i do
        match entry with
        | .scoped ns _ => fail s!"scoped instance for {ns} in {m}"
        | .global e =>
          let some n := e.globalName? | fail s!"unnamed instance in {m}"
          unless e.attrKind == .global do fail s!"instance {n} is not global"
          stored := stored.push (n, e.priority, e.synthOrder)
      for e in defaultInstanceExtension.getModuleEntries env i do
        fail s!"default instance {e.instanceName} in {m}"
  unless stored == registered do fail s!"stored instances {stored}, expected {registered}"
  let state := instanceExtension.getState env
  let mut active := 0
  for (n, e) in state.instanceNames.toList do
    if owned n then
      active := active + 1
      unless registered.contains (n, e.priority, e.synthOrder) do
        fail s!"instance {n} has priority {e.priority} and argument order {e.synthOrder}"
  unless active == registered.size do fail s!"{active} active instances, expected {registered.size}"
  for (cls, l) in (defaultInstanceExtension.getState env).defaultInstances.toList do
    for (n, _) in l do if owned n then fail s!"default instance {n} for {cls}"

/-! ### VerifyAxioms.lean, read from disk -/

/-- VerifyAxioms.lean must be one import and then exactly the authored theorems, once each and in order. The whole text
is compared, so it can hold no comment, no blank line and no extra space. -/
def auditVerifyAxioms (authored : Array String) : MetaM Unit := do
  let text ← IO.FS.readFile "VerifyAxioms.lean"
  let want := "import RneFreeAlphabet" :: authored.toList.map ("#print axioms " ++ ·)
  if text == "\n".intercalate want ++ "\n" then return
  let lines := text.splitOn "\n"
  for (got, w) in lines.zip want do
    unless got == w do fail s!"VerifyAxioms.lean has '{got}' where '{w}' is expected"
  fail s!"VerifyAxioms.lean has {lines.length - 1} lines, expected {want.length}"

def linesOf (s : String) : Array String := ((s.splitOn "\n").filter (· != "")).toArray

def audit : MetaM Unit := do
  let env ← getEnv
  let mods := env.header.moduleNames
  let library := (linesOf metadata).map fun l => ((l.splitOn " ").head!).toName
  -- modules, imports, metadata counts
  let mut owned : Array (Name × Name) := #[]
  let mut found : Array String := #[]
  for i in [0:mods.size] do
    let m := mods[i]!
    let data := env.header.moduleData[i]!
    if library.contains m then
      for im in data.imports do
        unless im.module == `Init || library.contains im.module do fail s!"import {im.module} in {m}"
      found := found.push (metadataLine m data)
      for n in data.constNames do owned := owned.push (m, n)
    else unless [`Init, `Std, `Lean].contains m.getRoot do fail s!"unexpected module {m}"
  -- every constant, both directions
  let ownedSet := owned.foldl (fun s p => s.insert p.2) ({} : Std.HashSet Name)
  let act : StateRefT (Std.HashMap Expr FP) MetaM (Array String) := owned.mapM fun p => describe p.1 p.2
  let (lines, _) ← act.run {}
  if dump then
    IO.println "BEGIN METADATA"; for l in found do IO.println l
    IO.println "BEGIN INVENTORY"; for l in lines.qsort (· < ·) do IO.println l
    IO.println "END"
    return
  let want := linesOf metadata
  for l in found do unless want.contains l do fail s!"module metadata differs: {l}"
  unless found.size == want.size do fail "missing library module"
  let locked := (linesOf inventory).foldl (·.insert ·) ({} : Std.HashSet String)
  for l in lines do unless locked.contains l do fail s!"constant not in the inventory: {l}"
  let have_ := lines.foldl (·.insert ·) ({} : Std.HashSet String)
  for l in locked do unless have_.contains l do fail s!"inventory entry not in the library: {l}"
  for (_, n) in owned do
    let some ci := env.find? n | fail s!"missing {n}"
    match ci with
    | .axiomInfo _ | .opaqueInfo _ | .quotInfo _ => fail s!"axiom or opaque constant {n}"
    | _ => pure ()
    if ci.isUnsafe || ci.isPartial then
      -- Lean adds an `_unsafe_rec` twin to each recursive definition, for compiled code only
      let twin := match n with
        | .str p "_unsafe_rec" => ownedSet.contains p
        | _ => false
      unless twin || replaced.any (·.2 == n) do fail s!"unsafe or partial constant {n}"
    for a in ← collectAxioms n do
      unless a == ``propext || a == ``Quot.sound do fail s!"{n} uses {a}"
  -- authored theorems, their order in VerifyAxioms.lean, and their statements
  let authored := linesOf theorems
  let mut count := 0
  for (_, n) in owned do
    if (← findDeclarationRanges? n).isSome then
      if let some (.thmInfo _) := env.find? n then
        if authored.contains (toString n) then count := count + 1
        else unless (n matches .str _ _) && projections.contains n do fail s!"unexpected theorem {n}"
  unless count == authored.size do fail s!"{count} authored theorems, expected {authored.size}"
  auditVerifyAxioms authored
  let act : AuditM Unit := do
    for (_, n) in owned do
      if (← findDeclarationRanges? n).isSome then
        match env.find? n with
        | some (.thmInfo _) => pure ()
        | _ => push n (expName n)
    drain ownedSet.contains
    for t in authored do
      let n := t.toName
      let some (.thmInfo x) := env.find? n | fail s!"missing theorem {n}"
      let some (.defnInfo s) := env.find? (sigName n) | fail s!"no written statement of {n}"
      need (x.levelParams == s.levelParams) s!"universe parameters of {n}"
      need (← eqExprStrict ownedSet.contains x.type s.value) s!"statement of {n}"
    drain ownedSet.contains
  let ((), st) ← act.run {}
  for h in headlines do
    unless authored.contains (toString h) do fail s!"headline {h} is not an authored theorem"
    let axs := (← collectAxioms h).qsort Name.lt
    unless axs == #[``Quot.sound, ``propext] || axs == #[``propext, ``Quot.sound] || axiomFreeOk.contains (h, axs.size) do
      fail s!"axiom set of headline {h}: {axs}"
  auditInstances library ownedSet.contains
  attrChecks (owned.map (·.2))
  IO.println s!"modules={library.size} constants={owned.size} theorems={authored.size} definitions_locked={st.locked.size} headlines={headlines.size} instances={registered.size}"
  IO.println "RNE_CHECK_SIGNATURES_ALL_OK=1"

run_cmd liftTermElabM audit

end RneFreeAudit
