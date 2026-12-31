import RneFreeAlphabet.LocalLarge
import RneFreeAlphabet.LocalSmall
import RneFreeAlphabet.SmallLetters
import RneFreeAlphabet.ResidueClasses
/-! # Complete classification: when does the serial fold remember its whole word?
`free_iff_no_pattern` holds for EVERY set A of positive integers, finite or infinite. -/
namespace RneFree

theorem Pattern.mono {A B : Nat → Prop} (h : ∀ a, A a → B a) (P : Pattern A) : Pattern B := by
  cases P with
  | f1 z y a b c d e => exact .f1 z y (h _ a) (h _ b) c d e
  | f2 z a b i j k l m n o => exact .f2 z a b (h _ i) (h _ j) (h _ k) l m n o
  | f3 z a b i j k l m n o => exact .f3 z a b (h _ i) (h _ j) (h _ k) l m n o
  | f4 a c b i j k l m n o p => exact .f4 a c b (h _ i) (h _ j) (h _ k) l m n o p
  | f5 a i j k => exact .f5 a (h _ i) (h _ j) k
  | f6 u d e i j k l m n o => exact .f6 u d e (h _ i) (h _ j) (h _ k) l m n o
  | f7 u d e f i j k l m n o p q r => exact .f7 u d e f (h _ i) (h _ j) (h _ k) (h _ l) m n o p q r
  | f8 s d i j k l => exact .f8 s d (h _ i) (h _ j) k l
  | f9 e f i j k l m n => exact .f9 e f (h _ i) (h _ j) (h _ k) l m n
  | f10 u e i j k l m n => exact .f10 u e (h _ i) (h _ j) (h _ k) l m n

/-- the decoder on the finitely many letters that occur -/
theorem sig_inj (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP0 : ¬ Pattern A) (w v : List Nat)
    (iw : In A w) (iv : In A v) (S : Sig .flat w.reverse v.reverse) : w = v := by
  have done : w.reverse = v.reverse → w = v := fun h => List.reverse_inj.mp h
  apply done
  let L := w ++ v
  have LA : ∀ a, a ∈ L → A a := fun a h => in_app iw iv a h
  have NP : ¬ Pattern (fun a => a ∈ L) := fun P => NP0 (P.mono LA)
  have Lpos : ∀ a, a ∈ L → 0 < a := fun a h => pos a (LA a h)
  have mw : ∀ a, a ∈ w → a ∈ L := fun a h => List.mem_append_left _ h
  have mv : ∀ a, a ∈ v → a ∈ L := fun a h => List.mem_append_right _ h
  have rw' : In (fun a => a ∈ L) w.reverse := fun a h => mw a (List.mem_reverse.mp h)
  have rv' : In (fun a => a ∈ L) v.reverse := fun a h => mv a (List.mem_reverse.mp h)
  have one : ∀ r, (r = 1 ∨ r = 2 ∨ r = 3) → (∀ a, a ∈ L → a % 4 = 0 ∨ a % 4 = r) → w.reverse = v.reverse := by
    intro r hr cls
    have lw : Loc (rst .flat w.reverse) ∧ Loc (rst .flat v.reverse) := by
      rcases hr with h|h|h <;> subst h
      · exact ⟨loc1 w fun a h => ⟨Lpos a (mw a h), cls a (mw a h)⟩, loc1 v fun a h => ⟨Lpos a (mv a h), cls a (mv a h)⟩⟩
      · exact ⟨loc2 w fun a h => ⟨Lpos a (mw a h), cls a (mw a h)⟩, loc2 v fun a h => ⟨Lpos a (mv a h), cls a (mv a h)⟩⟩
      · refine ⟨loc3 w fun a h => ?_, loc3 v fun a h => ?_⟩
        · have := Lpos a (mw a h); have := cls a (mw a h); omega
        · have := Lpos a (mv a h); have := cls a (mv a h); omega
    exact decode1 _ Lpos NP r hr cls _ _ rw' rv' S.1 (sync _ _ lw.1 lw.2 S)
  by_cases c1 : ∃ a, a ∈ L ∧ ¬ (a % 4 = 0 ∨ a % 4 = 1)
  · by_cases c2 : ∃ a, a ∈ L ∧ ¬ (a % 4 = 0 ∨ a % 4 = 2)
    · by_cases c3 : ∃ a, a ∈ L ∧ ¬ (a % 4 = 0 ∨ a % 4 = 3)
      · obtain ⟨x, hx, kx⟩ := c1
        obtain ⟨y, hy, ky⟩ := c2
        obtain ⟨z, hz, kz⟩ := c3
        -- an odd letter o and a letter b of another nonzero class
        have mix : ∃ o b, o ∈ L ∧ b ∈ L ∧ o % 2 = 1 ∧ b % 4 ≠ 0 ∧ b % 4 ≠ o % 4 := by
          by_cases h : y % 4 = 1
          · exact ⟨y, x, hy, hx, by omega, by omega, by omega⟩
          · exact ⟨y, z, hy, hz, by omega, by omega, by omega⟩
        obtain ⟨o, b, ho, hb, o1, b0, bo⟩ := mix
        have nz : ∀ a, a ∈ L → a % 4 ≠ 0 := fun a ha a0 => NP (.f3 a o b ha ho hb a0 o1 b0 bo)
        have uq : ∀ a c, a ∈ L → c ∈ L → a % 2 = 1 → c % 4 = a % 4 → a = c := by
          intro a c ha hc a1 ca
          by_cases n : a = c
          · exact n
          · exfalso
            by_cases h : b % 4 = a % 4
            · exact NP (.f4 a c o ha hc ho a1 n ca (by omega) (by omega))
            · exact NP (.f4 a c b ha hc hb a1 n ca b0 h)
        have d1 : 1 ∈ L ∨ ¬ 1 ∈ L := by
          by_cases h : ∃ a, a ∈ L ∧ a = 1
          · obtain ⟨a, ha, e⟩ := h; rw [e] at ha; exact Or.inl ha
          · exact Or.inr fun k => h ⟨1, k, rfl⟩
        rcases d1 with h1|h1
        · have n3 : ∀ a, a ∈ L → a % 4 ≠ 3 := fun a ha a3 => NP (.f8 1 a h1 ha (Or.inl rfl) a3)
          have x2 : x % 4 = 2 := by have := n3 x hx; omega
          have all : ∀ a, a ∈ L → a = 1 ∨ a = x := by
            intro a ha
            have := n3 a ha
            have := nz a ha
            by_cases h : a % 4 = 1
            · exact Or.inl (uq a 1 ha h1 (by omega) (by omega))
            · by_cases n : a = x
              · exact Or.inr n
              · exact (NP (.f9 a x h1 ha hx (by omega) x2 n)).elim
          have x6 : x ≠ 2 := fun h => NP (.f5 1 h1 (by have k := hx; rw [h] at k; exact k) rfl)
          exact two 1 x (by omega) (by omega) (fun p u v iu iv => clash1 x x2 (by omega) p u v iu iv)
            _ _ .flat (fun a h => all a (rw' a h)) (fun a h => all a (rv' a h)) ⟨S.1, S.2.2⟩
        · have d2 : 2 ∈ L ∨ ¬ 2 ∈ L := by
            by_cases h : ∃ a, a ∈ L ∧ a = 2
            · obtain ⟨a, ha, e⟩ := h; rw [e] at ha; exact Or.inl ha
            · exact Or.inr fun k => h ⟨2, k, rfl⟩
          rcases d2 with h2|h2
          · have n3 : ∀ a, a ∈ L → a % 4 ≠ 3 := fun a ha a3 => NP (.f8 2 a h2 ha (Or.inr rfl) a3)
            have y1 : y % 4 = 1 := by have := n3 y hy; omega
            have all : ∀ a, a ∈ L → a = 2 ∨ a = y := by
              intro a ha
              have := n3 a ha
              have := nz a ha
              by_cases h : a % 4 = 1
              · exact Or.inr (uq a y ha hy (by omega) (by omega))
              · by_cases n : a = 2
                · exact Or.inl n
                · exact (NP (.f10 y a h2 hy ha y1 (by omega) n)).elim
            have y5 : y ≠ 1 := fun h => h1 (by rw [← h]; exact hy)
            exact two 2 y (by omega) (by omega) (fun p u v iu iv => clash2 y y1 (by omega) p u v iu iv)
              _ _ .flat (fun a h => all a (rw' a h)) (fun a h => all a (rv' a h)) ⟨S.1, S.2.2⟩
          · have L3 : ∀ a, a ∈ L → 3 ≤ a := by
              intro a ha
              have := Lpos a ha
              have : a ≠ 1 := fun h => h1 (by rw [← h]; exact ha)
              have : a ≠ 2 := fun h => h2 (by rw [← h]; exact ha)
              omega
            exact decode2 _ Lpos NP nz (fun a b ha hb a1 b1 => uq a b ha hb (by omega) (by omega))
              (fun a b ha hb a1 b1 => uq a b ha hb (by omega) (by omega)) _ _ rw' rv' S.1
              (sync _ _ (loc3 w fun a h => L3 a (mw a h)) (loc3 v fun a h => L3 a (mv a h)) S)
      · exact one 3 (by omega) fun a ha => Decidable.byContradiction fun h => c3 ⟨a, ha, h⟩
    · exact one 2 (by omega) fun a ha => Decidable.byContradiction fun h => c2 ⟨a, ha, h⟩
  · exact one 1 (by omega) fun a ha => Decidable.byContradiction fun h => c1 ⟨a, ha, h⟩

/-- A is free: different words over A are different serial maps. -/
def Free (A : Nat → Prop) : Prop := ∀ w v, In A w → In A v → Same w v → w = v

/-- finite test window: seeds -N..0 and +2 already determine the word -/
theorem window_recovers (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A) (N : Nat)
    (w v : List Nat) (iw : In A w) (iv : In A v) (hw : tot w ≤ N) (hv : tot v ≤ N)
    (h : SameOn N w v) : w = v :=
  sig_inj A pos NP w v iw iv (sig_of_same N w v hw hv h)

theorem R_legal (x : Int) : Legal (R x) := by
  have := R_cases x; unfold Legal; omega

theorem run_legal (w : List Nat) (x : Int) (h : Legal x) : Legal (run w x) := by
  induction w generalizing x with
  | nil => exact h
  | cons a w ih => exact ih _ (R_legal _)

theorem run_app (w v : List Nat) (x : Int) : run (w ++ v) x = run v (run w x) := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => exact ih _

theorem app_split (w v x y : List Nat) (pw : ∀ a, a ∈ w → 0 < a) (pv : ∀ a, a ∈ v → 0 < a)
    (h : w ++ x = v ++ y) (t : tot w = tot v) : w = v := by
  induction w generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons b v => have := pv b List.mem_cons_self; simp only [tot] at t; omega
  | cons a w ih =>
    cases v with
    | nil => have := pw a List.mem_cons_self; simp only [tot] at t; omega
    | cons b v =>
      simp only [List.cons_append] at h
      injection h with h1 h2
      subst h1
      rw [ih v (fun a h => pw a (List.mem_cons_of_mem _ h)) (fun a h => pv a (List.mem_cons_of_mem _ h)) h2
        (by simp only [tot] at t; omega)]

theorem same_tot (w v : List Nat) (h : Same w v) : tot w = tot v := by
  have := h (-((tot w + tot v : Nat):Int)) (Or.inl (by omega))
  rw [run_low _ _ (by omega), run_low _ _ (by omega)] at this; omega

/-- every forbidden pattern gives two different words of EQUAL LENGTH with the same serial map -/
theorem equal_length_collision (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (P : Pattern A) :
    ∃ w v, In A w ∧ In A v ∧ w.length = v.length ∧ w ≠ v ∧ Same w v := by
  obtain ⟨u, t, iu, it, n, S⟩ := coll_of_pattern P
  have H : Same u.reverse t.reverse := same_of_sig _ _ (by rw [List.reverse_reverse, List.reverse_reverse]; exact S)
  have i1 : In A u.reverse := fun a h => iu a (List.mem_reverse.mp h)
  have i2 : In A t.reverse := fun a h => it a (List.mem_reverse.mp h)
  refine ⟨u.reverse ++ t.reverse, t.reverse ++ u.reverse, in_app i1 i2, in_app i2 i1, ?_, ?_, ?_⟩
  · rw [List.length_append, List.length_append, Nat.add_comm]
  · intro h
    exact n (List.reverse_inj.mp (app_split _ _ _ _ (fun a h => pos a (i1 a h)) (fun a h => pos a (i2 a h)) h (same_tot _ _ H)))
  · intro x hx
    rw [run_app, run_app, ← H _ (run_legal _ x hx), ← H x hx]

/-- MAIN THEOREM -/
theorem free_iff_no_pattern (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) : Free A ↔ ¬ Pattern A := by
  constructor
  · intro F P
    obtain ⟨w, v, iw, iv, _, n, S⟩ := equal_length_collision A pos P
    exact n (F w v iw iv S)
  · intro NP w v iw iv S
    exact window_recovers A pos NP (tot w + tot v) w v iw iv (by omega) (by omega) (fun x _ _ l => S x l)

/-- the equal-length version has the same answer -/
theorem free_iff_equal_length (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) :
    (∀ w v, In A w → In A v → w.length = v.length → Same w v → w = v) ↔ ¬ Pattern A := by
  constructor
  · intro F P
    obtain ⟨w, v, iw, iv, l, n, S⟩ := equal_length_collision A pos P
    exact n (F w v iw iv l S)
  · intro NP w v iw iv _ S
    exact (free_iff_no_pattern A pos).mpr NP w v iw iv S

/-- any correct one-message summary of a block is injective on words -/
theorem message_injective (A : Nat → Prop) (pos : ∀ a, A a → 0 < a) (NP : ¬ Pattern A) {M : Type}
    (enc : List Nat → M) (dec : M → Int → Int)
    (ok : ∀ w, In A w → ∀ x, Legal x → dec (enc w) x = run w x)
    (w v : List Nat) (iw : In A w) (iv : In A v) (h : enc w = enc v) : w = v :=
  (free_iff_no_pattern A pos).mpr NP w v iw iv fun x hx => by rw [← ok w iw x hx, h, ok v iv x hx]

/-! ### Rounding bridge. B = 2^p; integers count ulps below B; valid while the running value is < 2B. -/

/-- keep N up to B; above B keep the nearest multiple of 2, ties to even significand N/2 -/
def fl (B N : Int) : Int :=
  if N ≤ B then N else if N % 2 = 0 then N else if (N / 2) % 2 = 0 then N - 1 else N + 1

theorem fl_spec (B N : Int) (h : B < N) : fl B N % 2 = 0 ∧ -1 ≤ fl B N - N ∧ fl B N - N ≤ 1 ∧
    (N % 2 = 1 → (fl B N / 2) % 2 = 0) := by
  unfold fl; refine ⟨?_, ?_, ?_, ?_⟩ <;> repeat' first | omega | split

def serial (B : Int) : List Nat → Int → Int
  | [], s => s
  | a :: w, s => serial B w (fl B (s + a))

theorem serial_eq_run (B : Int) (hB : B % 4 = 0) (w : List Nat) (x : Int) :
    serial B w (B + x) = B + run w x := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih =>
    have e : fl B (B + x + a) = B + R (x + a) := by
      have := R_cases (x + a); unfold fl; repeat' first | omega | split
    simp only [serial, run, e, ih]

/-- FP32 witness: equal length, equal sum 128, different serial results 2^24+4 and 2^24+8 -/
theorem fp32_witness :
    serial 16777216 (rep 16 [3, 5]) (16777216 - 122) = 16777220 ∧
    serial 16777216 (rep 16 [5, 3]) (16777216 - 122) = 16777224 := by decide +kernel

/-- pairwise freeness, and even triple-wise freeness, is not enough: {5,7,6,18} needs all four letters -/
theorem four_letter_obstruction : Pattern (fun a => a = 5 ∨ a = 7 ∨ a = 6 ∨ a = 18) :=
  .f7 5 7 6 18 (by simp) (by simp) (by simp) (by simp) rfl rfl rfl rfl (by decide) rfl
end RneFree
