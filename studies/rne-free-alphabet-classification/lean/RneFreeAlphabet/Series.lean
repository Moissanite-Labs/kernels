import RneFreeAlphabet.Count
namespace RneFree.Double
def C (n : Nat) : Nat := (counts n).f

-- Coefficients after multiplication by
-- (1-x)(1-x-x²)(1-x-2x²+x³) = 1-3x+6x³-3x⁴-2x⁵+x⁶.
theorem recurrence (n : Nat) :
    C (n+6) + 6*C (n+3) + C n = 3*C (n+5) + 3*C (n+2) + 2*C (n+1) := by
  unfold C
  rw [counts.eq_2 (n+5),counts.eq_2 (n+4),counts.eq_2 (n+3),counts.eq_2 (n+2),counts.eq_2 (n+1),counts.eq_2 n]
  dsimp only
  omega

theorem initial : [C 0,C 1,C 2,C 3,C 4,C 5] = [1,2,4,8,16,32] := by decide +kernel

-- An actual list of distinct class labels, with witnesses at exactly n.
def Words (a n : Nat) (w : W) := In (Pair a) w ∧ w.length = n
def label (a : Nat) (w : W) := norm a .flat w.reverse

theorem labels {a : Nat} (odd : a%2=1) (n : Nat) :
    Has (fun v => ∃ w, Words a n w ∧ label a w = v) (C n) ∧
    ∀ w u, Words a n w → Words a n u → (Same w u ↔ label a w = label a u) := by
  constructor
  · apply (count odd n).cast
    intro v
    constructor
    · rintro ⟨w,⟨i,l⟩,rfl⟩
      exact ⟨w.reverse,fun x h => i x (List.mem_reverse.mp h),by rw [List.length_reverse,l],rfl⟩
    · rintro ⟨w,i,l,rfl⟩
      exact ⟨w.reverse,⟨fun x h => i x (List.mem_reverse.mp h),by rw [List.length_reverse,l]⟩,
        by rw [label,List.reverse_reverse]⟩
  · intro w u i k
    exact same_iff odd w u (fun x h => i.1 x (List.mem_reverse.mp h))
      (fun x h => k.1 x (List.mem_reverse.mp h))
end RneFree.Double
