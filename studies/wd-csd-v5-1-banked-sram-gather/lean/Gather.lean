import Init

namespace Gather
set_option maxHeartbeats 8000000
set_option maxRecDepth 4096

-- Word offsets are relative to the start of one K or V plane.
def turn (r : Nat) := 23 * r + 31 * (r / 32)
def bank (x : Nat) := (x + turn (x / 32)) % 32
def encode (x : Nat) := x / 32 * 32 + bank x
def decode (y : Nat) :=
  y / 32 * 32 + (y + 32 - turn (y / 32) % 32) % 32

theorem coprime : Nat.gcd 23 32 = 1 ∧ Nat.gcd 31 32 = 1 := by decide

theorem unit_permutations (a b : Nat) :
    (23*a % 32 = 23*b % 32 ↔ a % 32 = b % 32) ∧
    (31*a % 32 = 31*b % 32 ↔ a % 32 = b % 32) := by
  omega

theorem physical_bank (x : Nat) : encode x % 32 = bank x := by
  unfold encode bank
  omega

theorem same_segment (x : Nat) : encode x / 32 = x / 32 := by
  unfold encode bank
  omega

theorem in_plane (x n : Nat) (h : x < 32*n) : encode x < 32*n := by
  have := same_segment x
  omega

theorem decode_encode (x : Nat) : decode (encode x) = x := by
  unfold decode
  rw [same_segment]
  unfold encode bank
  omega

theorem encode_decode (x : Nat) : encode (decode x) = x := by
  have h : decode x / 32 = x / 32 := by unfold decode; omega
  unfold encode bank
  rw [h]
  unfold decode
  omega

theorem address_bijection :
    (∀ i j, encode i = encode j → i = j) ∧ (∀ y, ∃ x, encode x = y) := by
  constructor
  · intro i j h
    exact (decode_encode i).symm.trans ((congrArg decode h).trans (decode_encode j))
  · exact fun y => ⟨decode y, encode_decode y⟩

def plain (s : Nat) (i : Fin 32) := (i.val*s) % 32
def skew (s : Nat) (i : Fin 32) := bank (i.val*s)
def degree (f : Fin 32 → Nat) : Nat :=
  (List.range 32).foldl (fun n b => max n ((List.finRange 32).countP (fun i => f i == b))) 0

theorem aligned_injective :
    ∀ (e : Fin 11) (i j : Fin 32), skew (2^e.val) i = skew (2^e.val) j → i = j :=
  by decide +kernel

theorem aligned_degrees :
    ∀ e : Fin 11, degree (skew (2^e.val)) = 1 ∧
      degree (plain (2^e.val)) = min 32 (2^e.val) := by decide +kernel

-- Translating a full warp by a multiple of 1024 and a column in the low digit
-- adds one common rotation for strides divisible by 32.
theorem column_rotation (r c n : Nat) (hc : c < 32) :
    bank (1024*r + 32*n + c) = (bank (32*n) + c + 31*r) % 32 := by
  unfold bank turn
  rw [show (1024*r + 32*n + c)/32 = 32*r+n by omega,
      show (32*r+n)/32 = r+n/32 by omega, show 32*n/32 = n by omega]
  omega

theorem column_injective (r c : Nat) (hc : c < 32) {s : Nat}
    (hs : s = 2 ∨ s = 4) (i j : Fin 32)
    (h : bank (1024*r + 32*(s*i.val) + c) = bank (1024*r + 32*(s*j.val) + c)) :
    i = j := by
  rw [column_rotation _ _ _ hc, column_rotation _ _ _ hc] at h
  have eq : bank (32*(s*i.val)) = bank (32*(s*j.val)) := by
    unfold bank at *
    omega
  rcases hs with he | he
  · apply aligned_injective ⟨6, by decide⟩ i j
    change bank (i.val*64) = bank (j.val*64)
    rw [show i.val*64 = 32*(s*i.val) by subst s; omega,
        show j.val*64 = 32*(s*j.val) by subst s; omega]
    exact eq
  · apply aligned_injective ⟨7, by decide⟩ i j
    change bank (i.val*128) = bank (j.val*128)
    rw [show i.val*128 = 32*(s*i.val) by subst s; omega,
        show j.val*128 = 32*(s*j.val) by subst s; omega]
    exact eq

theorem feature_rotation (r c : Nat) (s : Nat) (hs : s = 2 ∨ s = 4)
    (hc : c < 32*s) (i : Fin 32) :
    bank (1024*r + 32*(s*i.val) + c) =
      (bank (32*(s*i.val)) + c + 23*(c/32) + 31*r) % 32 := by
  have q : (1024*r + 32*(s*i.val) + c)/32 = 32*r + s*i.val + c/32 := by omega
  have a : (32*r + s*i.val + c/32)/32 = r + (s*i.val)/32 := by
    rcases hs with he | he <;> subst s <;> omega
  unfold bank turn
  rw [q, a, show 32*(s*i.val)/32 = s*i.val by omega]
  omega

theorem all_features (r c s : Nat) (hs : s = 2 ∨ s = 4) (hc : c < 32*s)
    (i j : Fin 32)
    (h : bank (1024*r + 32*(s*i.val) + c) = bank (1024*r + 32*(s*j.val) + c)) :
    i = j := by
  rw [feature_rotation _ _ _ hs hc, feature_rotation _ _ _ hs hc] at h
  apply column_injective 0 0 (by decide) hs
  rw [column_rotation _ _ _ (by decide), column_rotation _ _ _ (by decide)]
  omega

theorem row_injective (r : Nat) (i j : Fin 32)
    (h : bank (32*r + i.val) = bank (32*r + j.val)) : i = j := by
  unfold bank at h
  rw [show (32*r + i.val)/32 = r by omega, show (32*r + j.val)/32 = r by omega] at h
  omega

theorem unaligned_failure : degree (fun i => bank (32 + 32*i.val)) = 2 := by decide +kernel

-- F_h rotates within each h-word block. Here h=B=32.
def fieldBank (d x : Nat) := (x%32 + ((x/32)*32)%d)%32
def width (d : Nat) := (d + 32 - Nat.gcd 32 d + 31)/32

theorem width_step (d : Nat) :
    width d = (d+31)/32 + (if (d+31)/32*32 - d + Nat.gcd 32 d < 32 then 1 else 0) := by
  have hg : Nat.gcd 32 d ≤ 32 := Nat.le_of_dvd (by decide) (Nat.gcd_dvd_left 32 d)
  unfold width
  split <;> omega

theorem aligned_width (m : Nat) : width (32*m) = m := by
  have eq : Nat.gcd 32 (32*m) = 32 := Nat.gcd_eq_left (by exact ⟨m, rfl⟩)
  unfold width
  rw [eq]
  omega

-- For aligned fields exactly b, b+32, ..., b+32*(m-1) occur at bank b.
theorem field_image (m b f : Nat) (hb : b < 32) :
    (∃ x, x < 32*(32*m) ∧ fieldBank (32*m) x = b ∧ x%(32*m) = f) ↔
    ∃ j, j < width (32*m) ∧ f = b + 32*j := by
  rw [aligned_width]
  have fb (x : Nat) : fieldBank (32*m) x = x%32 := by
    unfold fieldBank
    rw [Nat.mul_comm (x/32), Nat.mul_mod_mul_left]
    omega
  constructor
  · rintro ⟨x,hx,hb',rfl⟩
    rw [fb] at hb'
    have hm : 0 < 32*m := by omega
    have := Nat.mod_lt x hm
    have hh := Nat.mod_mod_of_dvd x (show 32 ∣ 32*m from ⟨m,rfl⟩)
    exact ⟨x%(32*m)/32, by omega, by omega⟩
  · rintro ⟨j,hj,rfl⟩
    refine ⟨b + 32*j, by omega, ?_, Nat.mod_eq_of_lt (by omega)⟩
    rw [fb]
    omega

-- One page contains 32 survivors, two planes, four bytes per word.
def pageBytes (d : Nat) := 8 * 32 * 32 * width d
def pages (capacity d k : Nat) := min ((k+31)/32) (capacity / pageBytes d)
def residents (capacity d k : Nat) := min k (32 * pages capacity d k)

theorem page_cost (m : Nat) : pageBytes (32*m) = 8*32*(32*m) := by
  unfold pageBytes
  rw [aligned_width]
  omega

theorem page_iff (cap d k n : Nat) (hp : 0 < pageBytes d) :
    n ≤ pages cap d k ↔ n ≤ (k+31)/32 ∧ n * pageBytes d ≤ cap := by
  rw [pages, Nat.le_min, Nat.le_div_iff_mul_le hp]

theorem allocated_fits (cap d k : Nat) (hp : 0 < pageBytes d) :
    pages cap d k * pageBytes d ≤ cap :=
  ((page_iff cap d k _ hp).mp (Nat.le_refl _)).2

theorem survivor_threshold (cap d k : Nat) (hp : 0 < pageBytes d) :
    residents cap d k = k ↔ (k+31)/32 * pageBytes d ≤ cap := by
  rw [← Nat.le_div_iff_mul_le hp]
  unfold residents pages
  omega

theorem adaptive_erasure {Ω : Type} (choose : Ω → Nat) (cap d budget : Nat)
    (hp : 0 < pageBytes d) (fit : (budget+31)/32 * pageBytes d ≤ cap)
    (bounded : ∀ w, choose w ≤ budget) (w : Ω) :
    residents cap d (choose w) = choose w := by
  apply (survivor_threshold _ _ _ hp).mpr
  exact Nat.le_trans (Nat.mul_le_mul_right _ (by have := bounded w; omega)) fit

theorem measured_limits :
    65536 / pageBytes 64 = 4 ∧ 65536 / pageBytes 128 = 2 := by decide

-- A gather reads the compact slot, not the original token number.
def staged {α : Type} (src : Nat → Nat → α) (ids : Nat → Nat) (d y : Nat) :=
  src (ids (decode y / d)) (decode y % d)

theorem gather_row {α : Type} (src : Nat → Nat → α) (ids : Nat → Nat)
    (d r c : Nat) (hc : c < d) :
    staged src ids d (encode (r*d+c)) = src (ids r) c := by
  unfold staged
  rw [decode_encode, Nat.mul_comm r, Nat.mul_add_mod, Nat.mod_eq_of_lt hc,
      Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc, Nat.add_zero]

theorem gather_kv {α : Type} (key value : Nat → Nat → α) (ids : Nat → Nat)
    (d r : Nat) :
    (fun c : Fin d => (staged key ids d (encode (r*d+c.val)),
                       staged value ids d (encode (r*d+c.val)))) =
    (fun c : Fin d => (key (ids r) c.val, value (ids r) c.val)) := by
  funext c
  rw [gather_row _ _ _ _ _ c.isLt, gather_row _ _ _ _ _ c.isLt]

end Gather
