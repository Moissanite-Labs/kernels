import Init
namespace Circuits
set_option maxHeartbeats 6000000
set_option maxRecDepth 8192

def position (s : Bool) (w i j : Nat) : Nat :=
  if s then
    let x := min i j
    let y := max i j
    (match x with | 0 => 0 | 1 => 3 | 2 => 5 | _ => 6) + y
  else i*w+j

-- Coefficients of the scaled matrix product on a pair of formal basis elements.
def target (m k n : Nat) (s : Bool) (d : Int) (i j : Nat) : List Int :=
  (List.range (m*n)).map fun q =>
    (List.range k).foldl (fun acc t =>
      if position s k (q/n) t == i && position s n t (q%n) == j then acc + d else acc) 0

theorem certified {f : Nat → Nat → List Int × Bool} {a b m k n : Nat} {s : Bool} {d : Int}
    (ok : ((List.range a).all fun i => (List.range b).all fun j =>
      decide (f i j = (target m k n s d i j, true))) = true) :
    ∀ i j : Nat, i < a → j < b → f i j = (target m k n s d i j, true) := by
  intro i j hi hj
  have h := List.all_eq_true.mp ok i (List.mem_range.mpr hi)
  exact of_decide_eq_true (List.all_eq_true.mp h j (List.mem_range.mpr hj))

def atgl (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let a11 : Int := if i == 10 then 1 else 0
  let a12 : Int := if i == 11 then 1 else 0
  let a13 : Int := if i == 12 then 1 else 0
  let a14 : Int := if i == 13 then 1 else 0
  let a15 : Int := if i == 14 then 1 else 0
  let a16 : Int := if i == 15 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a17 : Int := (a2 + (a14)) % 2
  let a18 : Int := (a1 + (a14)) % 2
  let a19 : Int := (a1 + (a13)) % 2
  let a20 : Int := (a3 + (a4)) % 2
  let a21 : Int := (a15 + (a20)) % 2
  let a22 : Int := (a10 + (a17)) % 2
  let a23 : Int := (a1 + (a15)) % 2
  let a24 : Int := (a3 + (a15)) % 2
  let a25 : Int := (a11 + (a22)) % 2
  let a26 : Int := (a7 + (a8)) % 2
  let a27 : Int := (a16 + (a21)) % 2
  let a28 : Int := (a14 + (a20)) % 2
  let a29 : Int := (a9 + (a22)) % 2
  let a30 : Int := (a12 + (a27)) % 2
  let a31 : Int := (a11 + (a30)) % 2
  let a32 : Int := (a9 + (a31)) % 2
  let a33 : Int := (a28 + (a11)) % 2
  let a34 : Int := (a10 + (a33)) % 2
  let a35 : Int := (a6 + (a34)) % 2
  let a36 : Int := (a26 + (a35)) % 2
  let a37 : Int := (a7 + (a35)) % 2
  let a38 : Int := (a12 + (a36)) % 2
  let a39 : Int := (a4 + (a37)) % 2
  let a40 : Int := (a32 + (a15)) % 2
  let a41 : Int := (a13 + (a40)) % 2
  let a42 : Int := (a5 + (a41)) % 2
  let a43 : Int := (a7 + (a42)) % 2
  let a44 : Int := (a8 + (a43)) % 2
  let a45 : Int := (a16 + (a44)) % 2
  let a46 : Int := (a11 + (a3)) % 2
  let a47 : Int := (a7 + (a46)) % 2
  let a48 : Int := (a39 + (a47)) % 2
  let a49 : Int := (a38 + (a48)) % 2
  let a50 : Int := (a45 + (a49)) % 2
  let a51 : Int := (a47 + (a50)) % 2
  let a52 : Int := (a47 + (a22)) % 2
  let a53 : Int := (a1 + (a52)) % 2
  let a54 : Int := (a5 + (a53)) % 2
  let a55 : Int := (a6 + (a53)) % 2
  let a56 : Int := (a7 + (a53)) % 2
  let a57 : Int := (a45 + (a13)) % 2
  let a58 : Int := (a14 + (a57)) % 2
  let a59 : Int := (a58 + (a5)) % 2
  let a60 : Int := (a26 + (a59)) % 2
  let a61 : Int := (a6 + (a59)) % 2
  let b17 : Int := (b5 + (b6)) % 2
  let b18 : Int := (b1 + (b2)) % 2
  let b19 : Int := (b1 + (b6)) % 2
  let b20 : Int := (b14 + (b16)) % 2
  let b21 : Int := (b6 + (b13)) % 2
  let b22 : Int := (b3 + (b18)) % 2
  let b23 : Int := (b10 + (b14)) % 2
  let b24 : Int := (b13 + (b23)) % 2
  let b25 : Int := (b9 + (b24)) % 2
  let b26 : Int := (b3 + (b4)) % 2
  let b27 : Int := (b5 + (b8)) % 2
  let b28 : Int := (b7 + (b8)) % 2
  let b29 : Int := (b15 + (b16)) % 2
  let b30 : Int := (b10 + (b24)) % 2
  let b31 : Int := (b1 + (b4)) % 2
  let b32 : Int := (b20 + (b27)) % 2
  let b33 : Int := (b7 + (b22)) % 2
  let b34 : Int := (b15 + (b22)) % 2
  let b35 : Int := (b1 + (b23)) % 2
  let b36 : Int := (b20 + (b31)) % 2
  let b37 : Int := (b11 + (b25)) % 2
  let b38 : Int := (b15 + (b37)) % 2
  let b39 : Int := (b10 + (b36)) % 2
  let b40 : Int := (b7 + (b38)) % 2
  let b41 : Int := (b12 + (b39)) % 2
  let b42 : Int := (b31 + (b41)) % 2
  let b43 : Int := (b29 + (b39)) % 2
  let b44 : Int := (b26 + (b43)) % 2
  let b45 : Int := (b11 + (b41)) % 2
  let b46 : Int := (b27 + (b42)) % 2
  let b47 : Int := (b43 + (b45)) % 2
  let b48 : Int := (b9 + (b46)) % 2
  let b49 : Int := (b47 + (b48)) % 2
  let b50 : Int := (b28 + (b49)) % 2
  let b51 : Int := (b29 + (b49)) % 2
  let b52 : Int := (b41 + (b7)) % 2
  let b53 : Int := (b3 + (b52)) % 2
  let b54 : Int := (b4 + (b52)) % 2
  let b55 : Int := (b47 + (b54)) % 2
  let b56 : Int := (b28 + (b54)) % 2
  let b57 : Int := (b34 + (b14)) % 2
  let b58 : Int := (b6 + (b57)) % 2
  let b59 : Int := (b58 + (b29)) % 2
  let b60 : Int := (b28 + (b59)) % 2
  let b61 : Int := (b26 + (b59)) % 2
  let z1 : Int := a17 * b17
  let z2 : Int := a28 * b32
  let z3 : Int := a18 * b33
  let z4 : Int := a14 * b60
  let z5 : Int := a19 * b18
  let z6 : Int := a9 * b61
  let z7 : Int := a29 * b19
  let z8 : Int := a60 * b20
  let z9 : Int := a45 * b34
  let z10 : Int := a38 * b21
  let z11 : Int := a49 * b58
  let z12 : Int := a58 * b22
  let z13 : Int := a61 * b6
  let z14 : Int := a50 * b44
  let z15 : Int := a51 * b35
  let z16 : Int := a47 * b55
  let z17 : Int := a32 * b36
  let z18 : Int := a43 * b23
  let z19 : Int := a30 * b24
  let z20 : Int := a11 * b48
  let z21 : Int := a20 * b51
  let z22 : Int := a21 * b37
  let z23 : Int := a39 * b40
  let z24 : Int := a55 * b7
  let z25 : Int := a35 * b49
  let z26 : Int := a22 * b56
  let z27 : Int := a15 * b45
  let z28 : Int := a23 * b41
  let z29 : Int := a36 * b13
  let z30 : Int := a37 * b38
  let z31 : Int := a24 * b25
  let z32 : Int := a25 * b46
  let z33 : Int := a5 * b26
  let z34 : Int := a44 * b15
  let z35 : Int := a7 * b47
  let z36 : Int := a34 * b27
  let z37 : Int := a6 * b28
  let z38 : Int := a26 * b29
  let z39 : Int := a27 * b30
  let z40 : Int := a56 * b42
  let z41 : Int := a48 * b50
  let z42 : Int := a1 * b53
  let z43 : Int := a41 * b31
  let z44 : Int := a42 * b43
  let z45 : Int := a31 * b39
  let z46 : Int := a53 * b54
  let z47 : Int := a54 * b1
  let z48 : Int := (z40 + (z47)) % 2
  let z49 : Int := (z2 + (z36)) % 2
  let z50 : Int := (z25 + (z21)) % 2
  let z51 : Int := (z36 + (z21)) % 2
  let z52 : Int := (z30 + (z51)) % 2
  let z53 : Int := (z22 + (z51)) % 2
  let z54 : Int := (z44 + (z18)) % 2
  let z55 : Int := (z14 + (z15)) % 2
  let z56 : Int := (z18 + (z15)) % 2
  let z57 : Int := (z19 + (z56)) % 2
  let z58 : Int := (z45 + (z56)) % 2
  let z59 : Int := (z46 + (z48)) % 2
  let z60 : Int := (z59 + (z24)) % 2
  let z61 : Int := (z38 + (z60)) % 2
  let z62 : Int := (z35 + (z60)) % 2
  let z63 : Int := (z61 + (z37)) % 2
  let z64 : Int := (z50 + (z37)) % 2
  let z65 : Int := (z33 + (z62)) % 2
  let z66 : Int := (z64 + (z62)) % 2
  let z67 : Int := (z23 + (z52)) % 2
  let z68 : Int := (z52 + (z66)) % 2
  let z69 : Int := (z41 + (z66)) % 2
  let z70 : Int := (z47 + (z67)) % 2
  let z71 : Int := (z31 + (z67)) % 2
  let z72 : Int := (z69 + (z16)) % 2
  let z73 : Int := (z20 + (z72)) % 2
  let z74 : Int := (z53 + (z71)) % 2
  let z75 : Int := (z27 + (z74)) % 2
  let z76 : Int := (z26 + (z73)) % 2
  let z77 : Int := (z28 + (z75)) % 2
  let z78 : Int := (z48 + (z76)) % 2
  let z79 : Int := (z32 + (z76)) % 2
  let z80 : Int := (z70 + (z79)) % 2
  let z81 : Int := (z1 + (z79)) % 2
  let z82 : Int := (z78 + (z77)) % 2
  let z83 : Int := (z42 + (z77)) % 2
  let z84 : Int := (z8 + (z49)) % 2
  let z85 : Int := (z4 + (z49)) % 2
  let z86 : Int := (z47 + (z81)) % 2
  let z87 : Int := (z7 + (z81)) % 2
  let z88 : Int := (z24 + (z83)) % 2
  let z89 : Int := (z3 + (z83)) % 2
  let z90 : Int := (z10 + (z87)) % 2
  let z91 : Int := (z12 + (z85)) % 2
  let z92 : Int := (z89 + (z85)) % 2
  let z93 : Int := (z86 + (z92)) % 2
  let z94 : Int := (z5 + (z92)) % 2
  let z95 : Int := (z68 + (z29)) % 2
  let z96 : Int := (z90 + (z29)) % 2
  let z97 : Int := (z11 + (z13)) % 2
  let z98 : Int := (z96 + (z13)) % 2
  let z99 : Int := (z72 + (z98)) % 2
  let z100 : Int := (z57 + (z98)) % 2
  let z101 : Int := (z9 + (z94)) % 2
  let z102 : Int := (z75 + (z43)) % 2
  let z103 : Int := (z54 + (z43)) % 2
  let z104 : Int := (z74 + (z34)) % 2
  let z105 : Int := (z103 + (z34)) % 2
  let z106 : Int := (z71 + (z100)) % 2
  let z107 : Int := (z39 + (z100)) % 2
  let z108 : Int := (z97 + (z101)) % 2
  let z109 : Int := (z91 + (z101)) % 2
  let z110 : Int := (z73 + (z58)) % 2
  let z111 : Int := (z6 + (z58)) % 2
  let z112 : Int := (z63 + (z105)) % 2
  let z113 : Int := (z65 + (z105)) % 2
  let z114 : Int := (z94 + (z107)) % 2
  let z115 : Int := (z17 + (z107)) % 2
  let z116 : Int := (z16 + (z113)) % 2
  let z117 : Int := (z111 + (z115)) % 2
  let z118 : Int := (z84 + (z115)) % 2
  let z119 : Int := (z108 + (z55)) % 2
  let z120 : Int := (z116 + (z55)) % 2
  let z121 : Int := (z120 + (z109)) % 2
  let z122 : Int := (z104 + (z109)) % 2
  let z123 : Int := (z110 + (z118)) % 2
  let z124 : Int := (z102 + (z118)) % 2
  let z125 : Int := (z119 + (z117)) % 2
  let z126 : Int := (z87 + (z117)) % 2
  ([z80, z93, z88, z82, z95, z125, z113, z112, z99, z126, z121, z123, z106, z114, z122, z124], true)
theorem atgl_exact : ∀ i j : Nat, i < 16 → j < 16 →
    atgl i j = (target 4 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms atgl_exact

def c3 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let a11 : Int := if i == 10 then 1 else 0
  let a12 : Int := if i == 11 then 1 else 0
  let a13 : Int := if i == 12 then 1 else 0
  let a14 : Int := if i == 13 then 1 else 0
  let a15 : Int := if i == 14 then 1 else 0
  let a16 : Int := if i == 15 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a17 : Int := (a4 + (a3)) % 2
  let a18 : Int := (a7 + (a4)) % 2
  let a19 : Int := (a8 + (a7)) % 2
  let a20 : Int := (a9 + (a1)) % 2
  let a21 : Int := (a11 + (a3)) % 2
  let a22 : Int := (a13 + (a5)) % 2
  let a23 : Int := (a16 + (a8)) % 2
  let a24 : Int := (a17 + (a11)) % 2
  let a25 : Int := (a19 + (a16)) % 2
  let a26 : Int := (a23 + (a21)) % 2
  let a27 : Int := (a24 + (a12)) % 2
  let a28 : Int := (a25 + (a15)) % 2
  let a29 : Int := (a27 + (a10)) % 2
  let a30 : Int := (a28 + (a14)) % 2
  let a31 : Int := (a29 + (a2)) % 2
  let a32 : Int := (a30 + (a6)) % 2
  let a33 : Int := (a31 + (a6)) % 2
  let a34 : Int := (a32 + (a2)) % 2
  let a35 : Int := (a3 + (a1)) % 2
  let a36 : Int := (a35 + (a2)) % 2
  let a37 : Int := (a34 + (a7)) % 2
  let a38 : Int := (a37 + (a3)) % 2
  let a39 : Int := (a37 + (a35)) % 2
  let a40 : Int := (a39 + (a5)) % 2
  let a41 : Int := (a39 + (a22)) % 2
  let a42 : Int := (a41 + (a15)) % 2
  let a43 : Int := (a42 + (a11)) % 2
  let a44 : Int := (a42 + (a36)) % 2
  let a45 : Int := (a43 + (a1)) % 2
  let a46 : Int := (a43 + (a9)) % 2
  let a47 : Int := (a45 + (a22)) % 2
  let a48 : Int := (a46 + (a10)) % 2
  let a49 : Int := (a48 + (a14)) % 2
  let a50 : Int := (a48 + (a44)) % 2
  let a51 : Int := (a49 + (a13)) % 2
  let a52 : Int := (a49 + (a22)) % 2
  let a53 : Int := (a51 + (a16)) % 2
  let a54 : Int := (a52 + (a20)) % 2
  let a55 : Int := (a53 + (a12)) % 2
  let a56 : Int := (a53 + (a50)) % 2
  let a57 : Int := (a55 + (a9)) % 2
  let a58 : Int := (a55 + (a20)) % 2
  let a59 : Int := (a56 + (a36)) % 2
  let a60 : Int := (a58 + (a5)) % 2
  let b17 : Int := (b10 + (b6)) % 2
  let b18 : Int := (b16 + (b8)) % 2
  let b19 : Int := (b17 + (b12)) % 2
  let b20 : Int := (b18 + (b14)) % 2
  let b21 : Int := (b18 + (b17)) % 2
  let b22 : Int := (b19 + (b9)) % 2
  let b23 : Int := (b20 + (b13)) % 2
  let b24 : Int := (b22 + (b5)) % 2
  let b25 : Int := (b23 + (b5)) % 2
  let b26 : Int := (b24 + (b8)) % 2
  let b27 : Int := (b25 + (b6)) % 2
  let b28 : Int := (b26 + (b4)) % 2
  let b29 : Int := (b27 + (b2)) % 2
  let b30 : Int := (b28 + (b1)) % 2
  let b31 : Int := (b29 + (b1)) % 2
  let b32 : Int := (b8 + (b7)) % 2
  let b33 : Int := (b32 + (b6)) % 2
  let b34 : Int := (b32 + (b22)) % 2
  let b35 : Int := (b4 + (b3)) % 2
  let b36 : Int := (b35 + (b33)) % 2
  let b37 : Int := (b35 + (b34)) % 2
  let b38 : Int := (b37 + (b1)) % 2
  let b39 : Int := (b37 + (b9)) % 2
  let b40 : Int := (b39 + (b11)) % 2
  let b41 : Int := (b40 + (b3)) % 2
  let b42 : Int := (b40 + (b35)) % 2
  let b43 : Int := (b42 + (b12)) % 2
  let b44 : Int := (b43 + (b16)) % 2
  let b45 : Int := (b44 + (b15)) % 2
  let b46 : Int := (b45 + (b9)) % 2
  let b47 : Int := (b45 + (b11)) % 2
  let b48 : Int := (b45 + (b13)) % 2
  let b49 : Int := (b47 + (b10)) % 2
  let b50 : Int := (b49 + (b14)) % 2
  let b51 : Int := (b50 + (b2)) % 2
  let b52 : Int := (b51 + (b3)) % 2
  let b53 : Int := (b52 + (b15)) % 2
  let b54 : Int := (b53 + (b13)) % 2
  let b55 : Int := (b54 + (b1)) % 2
  let b56 : Int := (b13 + (b5)) % 2
  let b57 : Int := (b56 + (b21)) % 2
  let b58 : Int := (b56 + (b29)) % 2
  let b59 : Int := (b52 + (b50)) % 2
  let b60 : Int := (b59 + (b33)) % 2
  let b61 : Int := (b59 + (b54)) % 2
  let b62 : Int := (b9 + (b5)) % 2
  let b63 : Int := (b62 + (b21)) % 2
  let b64 : Int := (b62 + (b28)) % 2
  let z1 : Int := a36 * b34
  let z2 : Int := a58 * b54
  let z3 : Int := a19 * b49
  let z4 : Int := a23 * b57
  let z5 : Int := a49 * b2
  let z6 : Int := a22 * b30
  let z7 : Int := a27 * b18
  let z8 : Int := a18 * b45
  let z9 : Int := a2 * b24
  let z10 : Int := a7 * b46
  let z11 : Int := a45 * b28
  let z12 : Int := a47 * b64
  let z13 : Int := a54 * b58
  let z14 : Int := a42 * b42
  let z15 : Int := a33 * b20
  let z16 : Int := a5 * b55
  let z17 : Int := a20 * b31
  let z18 : Int := a30 * b6
  let z19 : Int := a28 * b17
  let z20 : Int := a39 * b37
  let z21 : Int := a55 * b52
  let z22 : Int := a17 * b43
  let z23 : Int := a24 * b44
  let z24 : Int := a25 * b47
  let z25 : Int := a34 * b19
  let z26 : Int := a1 * b38
  let z27 : Int := a51 * b51
  let z28 : Int := a57 * b60
  let z29 : Int := a44 * b26
  let z30 : Int := a60 * b53
  let z31 : Int := a29 * b8
  let z32 : Int := a56 * b61
  let z33 : Int := a21 * b63
  let z34 : Int := a4 * b48
  let z35 : Int := a43 * b41
  let z36 : Int := a41 * b40
  let z37 : Int := a53 * b50
  let z38 : Int := a59 * b33
  let z39 : Int := a50 * b27
  let z40 : Int := a46 * b4
  let z41 : Int := a31 * b23
  let z42 : Int := a52 * b29
  let z43 : Int := a6 * b25
  let z44 : Int := a26 * b21
  let z45 : Int := a32 * b22
  let z46 : Int := a38 * b39
  let z47 : Int := a40 * b36
  let z48 : Int := (z12 + (z44)) % 2
  let z49 : Int := (z46 + (z48)) % 2
  let z50 : Int := (z30 + (z49)) % 2
  let z51 : Int := (z13 + (z44)) % 2
  let z52 : Int := (z51 + (z50)) % 2
  let z53 : Int := (z42 + (z39)) % 2
  let z54 : Int := (z43 + (z53)) % 2
  let z55 : Int := (z54 + (z4)) % 2
  let z56 : Int := (z15 + (z50)) % 2
  let z57 : Int := (z56 + (z55)) % 2
  let z58 : Int := (z2 + (z32)) % 2
  let z59 : Int := (z41 + (z57)) % 2
  let z60 : Int := (z34 + (z58)) % 2
  let z61 : Int := (z60 + (z59)) % 2
  let z62 : Int := (z8 + (z49)) % 2
  let z63 : Int := (z62 + (z61)) % 2
  let z64 : Int := (z20 + (z1)) % 2
  let z65 : Int := (z10 + (z63)) % 2
  let z66 : Int := (z45 + (z64)) % 2
  let z67 : Int := (z66 + (z65)) % 2
  let z68 : Int := (z25 + (z48)) % 2
  let z69 : Int := (z68 + (z67)) % 2
  let z70 : Int := (z9 + (z69)) % 2
  let z71 : Int := (z11 + (z70)) % 2
  let z72 : Int := (z71 + (z33)) % 2
  let z73 : Int := (z29 + (z72)) % 2
  let z74 : Int := (z14 + (z73)) % 2
  let z75 : Int := (z27 + (z37)) % 2
  let z76 : Int := (z35 + (z74)) % 2
  let z77 : Int := (z24 + (z75)) % 2
  let z78 : Int := (z23 + (z76)) % 2
  let z79 : Int := (z3 + (z77)) % 2
  let z80 : Int := (z22 + (z78)) % 2
  let z81 : Int := (z18 + (z79)) % 2
  let z82 : Int := (z31 + (z80)) % 2
  let z83 : Int := (z47 + (z38)) % 2
  let z84 : Int := (z19 + (z81)) % 2
  let z85 : Int := (z28 + (z38)) % 2
  let z86 : Int := (z85 + (z82)) % 2
  let z87 : Int := (z16 + (z53)) % 2
  let z88 : Int := (z87 + (z32)) % 2
  let z89 : Int := (z26 + (z58)) % 2
  let z90 : Int := (z89 + (z1)) % 2
  let z91 : Int := (z90 + (z70)) % 2
  let z92 : Int := (z59 + (z91)) % 2
  let z93 : Int := (z57 + (z86)) % 2
  let z94 : Int := (z61 + (z78)) % 2
  let z95 : Int := (z69 + (z80)) % 2
  let z96 : Int := (z4 + (z65)) % 2
  let z97 : Int := (z96 + (z88)) % 2
  let z98 : Int := (z55 + (z79)) % 2
  let z99 : Int := (z63 + (z77)) % 2
  let z100 : Int := (z67 + (z81)) % 2
  let z101 : Int := (z100 + (z83)) % 2
  let z102 : Int := (z17 + (z52)) % 2
  let z103 : Int := (z102 + (z39)) % 2
  let z104 : Int := (z103 + (z33)) % 2
  let z105 : Int := (z104 + (z91)) % 2
  let z106 : Int := (z52 + (z7)) % 2
  let z107 : Int := (z106 + (z86)) % 2
  let z108 : Int := (z21 + (z52)) % 2
  let z109 : Int := (z108 + (z37)) % 2
  let z110 : Int := (z109 + (z76)) % 2
  let z111 : Int := (z40 + (z73)) % 2
  let z112 : Int := (z111 + (z82)) % 2
  let z113 : Int := (z112 + (z7)) % 2
  let z114 : Int := (z6 + (z64)) % 2
  let z115 : Int := (z114 + (z72)) % 2
  let z116 : Int := (z115 + (z88)) % 2
  let z117 : Int := (z5 + (z84)) % 2
  let z118 : Int := (z36 + (z74)) % 2
  let z119 : Int := (z118 + (z75)) % 2
  let z120 : Int := (z73 + (z83)) % 2
  let z121 : Int := (z120 + (z84)) % 2
  ([z92, z93, z94, z95, z97, z98, z99, z101, z105, z107, z110, z113, z116, z117, z119, z121], true)
theorem c3_exact : ∀ i j : Nat, i < 16 → j < 16 →
    c3 i j = (target 4 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms c3_exact

def f244 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a9 : Int := (a6 + (a8)) % 2
  let a10 : Int := (a5 + (a6)) % 2
  let a11 : Int := (a2 + (a10)) % 2
  let a12 : Int := (a1 + (a11)) % 2
  let a13 : Int := (a3 + (a7)) % 2
  let a14 : Int := (a2 + (a9)) % 2
  let a15 : Int := (a2 + (a6)) % 2
  let a16 : Int := (a3 + (a4)) % 2
  let a17 : Int := (a1 + (a13)) % 2
  let a18 : Int := (a1 + (a3)) % 2
  let a19 : Int := (a5 + (a17)) % 2
  let a20 : Int := (a10 + (a16)) % 2
  let a21 : Int := (a4 + (a14)) % 2
  let a22 : Int := (a4 + (a13)) % 2
  let a23 : Int := (a1 + (a16)) % 2
  let a24 : Int := (a8 + (a22)) % 2
  let a25 : Int := (a9 + (a18)) % 2
  let a26 : Int := (a19 + (a25)) % 2
  let b17 : Int := (b6 + (b14)) % 2
  let b18 : Int := (b13 + (b14)) % 2
  let b19 : Int := (b6 + (b18)) % 2
  let b20 : Int := (b13 + (b16)) % 2
  let b21 : Int := (b12 + (b16)) % 2
  let b22 : Int := (b12 + (b20)) % 2
  let b23 : Int := (b8 + (b4)) % 2
  let b24 : Int := (b5 + (b23)) % 2
  let b25 : Int := (b1 + (b24)) % 2
  let b26 : Int := (b19 + (b23)) % 2
  let b27 : Int := (b11 + (b3)) % 2
  let b28 : Int := (b4 + (b27)) % 2
  let b29 : Int := (b24 + (b27)) % 2
  let b30 : Int := (b12 + (b28)) % 2
  let b31 : Int := (b18 + (b15)) % 2
  let b32 : Int := (b28 + (b31)) % 2
  let b33 : Int := (b11 + (b31)) % 2
  let b34 : Int := (b6 + (b33)) % 2
  let b35 : Int := (b10 + (b9)) % 2
  let b36 : Int := (b2 + (b35)) % 2
  let b37 : Int := (b1 + (b36)) % 2
  let b38 : Int := (b33 + (b35)) % 2
  let b39 : Int := (b8 + (b6)) % 2
  let b40 : Int := (b7 + (b39)) % 2
  let b41 : Int := (b32 + (b40)) % 2
  let b42 : Int := (b36 + (b22)) % 2
  let b43 : Int := (b9 + (b42)) % 2
  let z1 : Int := a9 * b34
  let z2 : Int := a26 * b11
  let z3 : Int := a20 * b28
  let z4 : Int := a2 * b40
  let z5 : Int := a10 * b29
  let z6 : Int := a8 * b17
  let z7 : Int := a21 * b18
  let z8 : Int := a11 * b24
  let z9 : Int := a12 * b4
  let z10 : Int := a22 * b22
  let z11 : Int := a13 * b43
  let z12 : Int := a5 * b25
  let z13 : Int := a6 * b41
  let z14 : Int := a14 * b19
  let z15 : Int := a23 * b32
  let z16 : Int := a15 * b26
  let z17 : Int := a7 * b9
  let z18 : Int := a16 * b30
  let z19 : Int := a2 * b5
  let z20 : Int := a17 * b36
  let z21 : Int := a1 * b37
  let z22 : Int := a24 * b20
  let z23 : Int := a25 * b33
  let z24 : Int := a18 * b38
  let z25 : Int := a19 * b2
  let z26 : Int := a4 * b21
  let z27 : Int := (z2 + (z13)) % 2
  let z28 : Int := (z4 + (z15)) % 2
  let z29 : Int := (z7 + (z14)) % 2
  let z30 : Int := (z16 + (z14)) % 2
  let z31 : Int := (z10 + (z6)) % 2
  let z32 : Int := (z17 + (z6)) % 2
  let z33 : Int := (z21 + (z19)) % 2
  let z34 : Int := (z8 + (z19)) % 2
  let z35 : Int := (z12 + (z32)) % 2
  let z36 : Int := (z20 + (z32)) % 2
  let z37 : Int := (z9 + (z30)) % 2
  let z38 : Int := (z34 + (z30)) % 2
  let z39 : Int := (z22 + (z31)) % 2
  let z40 : Int := (z11 + (z31)) % 2
  let z41 : Int := (z35 + (z38)) % 2
  let z42 : Int := (z5 + (z38)) % 2
  let z43 : Int := (z27 + (z42)) % 2
  let z44 : Int := (z3 + (z42)) % 2
  let z45 : Int := (z28 + (z44)) % 2
  let z46 : Int := (z18 + (z44)) % 2
  let z47 : Int := (z43 + (z1)) % 2
  let z48 : Int := (z23 + (z1)) % 2
  let z49 : Int := (z40 + (z26)) % 2
  let z50 : Int := (z33 + (z24)) % 2
  let z51 : Int := (z36 + (z24)) % 2
  let z52 : Int := (z25 + (z48)) % 2
  let z53 : Int := (z29 + (z48)) % 2
  let z54 : Int := (z52 + (z51)) % 2
  let z55 : Int := (z49 + (z51)) % 2
  let z56 : Int := (z26 + (z46)) % 2
  let z57 : Int := (z39 + (z46)) % 2
  let z58 : Int := (z50 + (z55)) % 2
  let z59 : Int := (z45 + (z37)) % 2
  let z60 : Int := (z56 + (z37)) % 2
  let z61 : Int := (z55 + (z53)) % 2
  let z62 : Int := (z59 + (z53)) % 2
  ([z58, z61, z62, z60, z41, z54, z47, z57], true)
theorem f244_exact : ∀ i j : Nat, i < 8 → j < 16 →
    f244 i j = (target 2 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms f244_exact

def f333 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let a10 : Int := (a3 + (a6)) % 2
  let a11 : Int := (a1 + (a10)) % 2
  let a12 : Int := (a2 + (a11)) % 2
  let a13 : Int := (a6 + (a12)) % 2
  let a14 : Int := (a9 + (a13)) % 2
  let a15 : Int := (a5 + (a12)) % 2
  let a16 : Int := (a2 + (a14)) % 2
  let a17 : Int := (a8 + (a14)) % 2
  let a18 : Int := (a4 + (a15)) % 2
  let a19 : Int := (a7 + (a18)) % 2
  let a20 : Int := (a8 + (a19)) % 2
  let a21 : Int := (a19 + (a5)) % 2
  let a22 : Int := (a2 + (a21)) % 2
  let b10 : Int := (b3 + (b9)) % 2
  let b11 : Int := (b6 + (b9)) % 2
  let b12 : Int := (b1 + (b3)) % 2
  let b13 : Int := (b1 + (b7)) % 2
  let b14 : Int := (b1 + (b4)) % 2
  let b15 : Int := (b3 + (b14)) % 2
  let b16 : Int := (b11 + (b14)) % 2
  let b17 : Int := (b6 + (b15)) % 2
  let b18 : Int := (b13 + (b8)) % 2
  let b19 : Int := (b16 + (b18)) % 2
  let b20 : Int := (b2 + (b18)) % 2
  let b21 : Int := (b4 + (b19)) % 2
  let b22 : Int := (b5 + (b19)) % 2
  let b23 : Int := (b6 + (b21)) % 2
  let z1 : Int := a12 * b19
  let z2 : Int := a19 * b15
  let z3 : Int := a1 * b10
  let z4 : Int := a8 * b5
  let z5 : Int := a1 * b20
  let z6 : Int := a16 * b11
  let z7 : Int := a17 * b6
  let z8 : Int := a9 * b7
  let z9 : Int := a20 * b4
  let z10 : Int := a11 * b16
  let z11 : Int := a9 * b8
  let z12 : Int := a13 * b23
  let z13 : Int := a6 * b8
  let z14 : Int := a18 * b12
  let z15 : Int := a4 * b2
  let z16 : Int := a7 * b2
  let z17 : Int := a7 * b3
  let z18 : Int := a10 * b13
  let z19 : Int := a14 * b21
  let z20 : Int := a22 * b14
  let z21 : Int := a2 * b22
  let z22 : Int := a5 * b5
  let z23 : Int := a15 * b17
  let z24 : Int := (z4 + (z16)) % 2
  let z25 : Int := (z5 + (z21)) % 2
  let z26 : Int := (z15 + (z22)) % 2
  let z27 : Int := (z24 + (z11)) % 2
  let z28 : Int := (z19 + (z11)) % 2
  let z29 : Int := (z7 + (z6)) % 2
  let z30 : Int := (z28 + (z6)) % 2
  let z31 : Int := (z9 + (z30)) % 2
  let z32 : Int := (z8 + (z30)) % 2
  let z33 : Int := (z14 + (z12)) % 2
  let z34 : Int := (z12 + (z32)) % 2
  let z35 : Int := (z17 + (z34)) % 2
  let z36 : Int := (z3 + (z34)) % 2
  let z37 : Int := (z29 + (z35)) % 2
  let z38 : Int := (z2 + (z35)) % 2
  let z39 : Int := (z26 + (z13)) % 2
  let z40 : Int := (z1 + (z13)) % 2
  let z41 : Int := (z23 + (z10)) % 2
  let z42 : Int := (z40 + (z10)) % 2
  let z43 : Int := (z41 + (z38)) % 2
  let z44 : Int := (z33 + (z38)) % 2
  let z45 : Int := (z18 + (z42)) % 2
  let z46 : Int := (z42 + (z20)) % 2
  let z47 : Int := (z43 + (z20)) % 2
  let z48 : Int := (z32 + (z45)) % 2
  let z49 : Int := (z25 + (z45)) % 2
  let z50 : Int := (z46 + (z44)) % 2
  let z51 : Int := (z31 + (z44)) % 2
  ([z48, z49, z36, z50, z39, z47, z51, z27, z37], true)
theorem f333_exact : ∀ i j : Nat, i < 9 → j < 9 →
    f333 i j = (target 3 3 3 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms f333_exact

def f344 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let a11 : Int := if i == 10 then 1 else 0
  let a12 : Int := if i == 11 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a13 : Int := (a1 + (a3)) % 2
  let a14 : Int := (a5 + (a7)) % 2
  let a15 : Int := (a2 + (a4)) % 2
  let a16 : Int := (a5 + (a6)) % 2
  let a17 : Int := (a10 + (a14)) % 2
  let a18 : Int := (a15 + (a16)) % 2
  let a19 : Int := (a5 + (a10)) % 2
  let a20 : Int := (a11 + (a17)) % 2
  let a21 : Int := (a12 + (a20)) % 2
  let a22 : Int := (a2 + (a16)) % 2
  let a23 : Int := (a9 + (a10)) % 2
  let a24 : Int := (a11 + (a21)) % 2
  let a25 : Int := (a10 + (a12)) % 2
  let a26 : Int := (a1 + (a23)) % 2
  let a27 : Int := (a8 + (a16)) % 2
  let a28 : Int := (a8 + (a18)) % 2
  let a29 : Int := (a7 + (a22)) % 2
  let a30 : Int := (a3 + (a26)) % 2
  let a31 : Int := (a4 + (a26)) % 2
  let a32 : Int := (a8 + (a19)) % 2
  let a33 : Int := (a11 + (a30)) % 2
  let a34 : Int := (a3 + (a22)) % 2
  let a35 : Int := (a5 + (a25)) % 2
  let a36 : Int := (a2 + (a27)) % 2
  let a37 : Int := (a9 + (a25)) % 2
  let a38 : Int := (a1 + (a37)) % 2
  let a39 : Int := (a3 + (a28)) % 2
  let a40 : Int := (a4 + (a38)) % 2
  let a41 : Int := (a12 + (a33)) % 2
  let a42 : Int := (a3 + (a38)) % 2
  let a43 : Int := (a8 + (a35)) % 2
  let a44 : Int := (a7 + (a28)) % 2
  let b17 : Int := (b6 + (b14)) % 2
  let b18 : Int := (b4 + (b8)) % 2
  let b19 : Int := (b5 + (b13)) % 2
  let b20 : Int := (b16 + (b19)) % 2
  let b21 : Int := (b15 + (b17)) % 2
  let b22 : Int := (b2 + (b6)) % 2
  let b23 : Int := (b17 + (b10)) % 2
  let b24 : Int := (b2 + (b23)) % 2
  let b25 : Int := (b24 + (b1)) % 2
  let b26 : Int := (b16 + (b25)) % 2
  let b27 : Int := (b12 + (b26)) % 2
  let b28 : Int := (b9 + (b26)) % 2
  let b29 : Int := (b25 + (b13)) % 2
  let b30 : Int := (b9 + (b29)) % 2
  let b31 : Int := (b24 + (b30)) % 2
  let b32 : Int := (b31 + (b15)) % 2
  let b33 : Int := (b22 + (b32)) % 2
  let b34 : Int := (b10 + (b33)) % 2
  let b35 : Int := (b11 + (b33)) % 2
  let b36 : Int := (b27 + (b4)) % 2
  let b37 : Int := (b25 + (b36)) % 2
  let b38 : Int := (b1 + (b36)) % 2
  let b39 : Int := (b37 + (b3)) % 2
  let b40 : Int := (b23 + (b39)) % 2
  let b41 : Int := (b10 + (b40)) % 2
  let b42 : Int := (b11 + (b41)) % 2
  let b43 : Int := (b42 + (b21)) % 2
  let b44 : Int := (b7 + (b43)) % 2
  let b45 : Int := (b37 + (b44)) % 2
  let b46 : Int := (b31 + (b45)) % 2
  let b47 : Int := (b44 + (b20)) % 2
  let b48 : Int := (b8 + (b47)) % 2
  let b49 : Int := (b12 + (b48)) % 2
  let b50 : Int := (b9 + (b49)) % 2
  let z1 : Int := a42 * b26
  let z2 : Int := a26 * b37
  let z3 : Int := a13 * b40
  let z4 : Int := a43 * b15
  let z5 : Int := a14 * b50
  let z6 : Int := a1 * b38
  let z7 : Int := a27 * b5
  let z8 : Int := a44 * b34
  let z9 : Int := a28 * b30
  let z10 : Int := a15 * b6
  let z11 : Int := a5 * b46
  let z12 : Int := a29 * b48
  let z13 : Int := a2 * b8
  let z14 : Int := a30 * b41
  let z15 : Int := a31 * b17
  let z16 : Int := a16 * b7
  let z17 : Int := a17 * b49
  let z18 : Int := a10 * b18
  let z19 : Int := a32 * b19
  let z20 : Int := a13 * b27
  let z21 : Int := a33 * b12
  let z22 : Int := a34 * b42
  let z23 : Int := a35 * b31
  let z24 : Int := a36 * b20
  let z25 : Int := a37 * b1
  let z26 : Int := a18 * b21
  let z27 : Int := a14 * b35
  let z28 : Int := a19 * b45
  let z29 : Int := a20 * b11
  let z30 : Int := a21 * b9
  let z31 : Int := a22 * b44
  let z32 : Int := a23 * b3
  let z33 : Int := a24 * b33
  let z34 : Int := a25 * b22
  let z35 : Int := a38 * b24
  let z36 : Int := a39 * b28
  let z37 : Int := a40 * b16
  let z38 : Int := a41 * b10
  let z39 : Int := (z38 + (z35)) % 2
  let z40 : Int := (z1 + (z35)) % 2
  let z41 : Int := (z30 + (z25)) % 2
  let z42 : Int := (z40 + (z25)) % 2
  let z43 : Int := (z41 + (z23)) % 2
  let z44 : Int := (z33 + (z23)) % 2
  let z45 : Int := (z5 + (z11)) % 2
  let z46 : Int := (z27 + (z11)) % 2
  let z47 : Int := (z3 + (z6)) % 2
  let z48 : Int := (z20 + (z6)) % 2
  let z49 : Int := (z21 + (z2)) % 2
  let z50 : Int := (z14 + (z2)) % 2
  let z51 : Int := (z36 + (z42)) % 2
  let z52 : Int := (z48 + (z42)) % 2
  let z53 : Int := (z51 + (z37)) % 2
  let z54 : Int := (z39 + (z34)) % 2
  let z55 : Int := (z44 + (z34)) % 2
  let z56 : Int := (z8 + (z55)) % 2
  let z57 : Int := (z46 + (z55)) % 2
  let z58 : Int := (z29 + (z32)) % 2
  let z59 : Int := (z50 + (z32)) % 2
  let z60 : Int := (z22 + (z31)) % 2
  let z61 : Int := (z12 + (z31)) % 2
  let z62 : Int := (z58 + (z28)) % 2
  let z63 : Int := (z17 + (z28)) % 2
  let z64 : Int := (z62 + (z57)) % 2
  let z65 : Int := (z60 + (z26)) % 2
  let z66 : Int := (z56 + (z26)) % 2
  let z67 : Int := (z53 + (z24)) % 2
  let z68 : Int := (z61 + (z24)) % 2
  let z69 : Int := (z37 + (z52)) % 2
  let z70 : Int := (z49 + (z52)) % 2
  let z71 : Int := (z68 + (z19)) % 2
  let z72 : Int := (z70 + (z18)) % 2
  let z73 : Int := (z63 + (z18)) % 2
  let z74 : Int := (z71 + (z73)) % 2
  let z75 : Int := (z45 + (z73)) % 2
  let z76 : Int := (z65 + (z16)) % 2
  let z77 : Int := (z57 + (z16)) % 2
  let z78 : Int := (z76 + (z15)) % 2
  let z79 : Int := (z78 + (z59)) % 2
  let z80 : Int := (z47 + (z59)) % 2
  let z81 : Int := (z69 + (z13)) % 2
  let z82 : Int := (z74 + (z13)) % 2
  let z83 : Int := (z15 + (z10)) % 2
  let z84 : Int := (z66 + (z10)) % 2
  let z85 : Int := (z67 + (z9)) % 2
  let z86 : Int := (z84 + (z9)) % 2
  let z87 : Int := (z85 + (z7)) % 2
  let z88 : Int := (z19 + (z7)) % 2
  let z89 : Int := (z88 + (z75)) % 2
  let z90 : Int := (z43 + (z75)) % 2
  let z91 : Int := (z86 + (z4)) % 2
  let z92 : Int := (z77 + (z4)) % 2
  let z93 : Int := (z83 + (z80)) % 2
  let z94 : Int := (z54 + (z80)) % 2
  ([z87, z93, z79, z81, z89, z91, z92, z82, z90, z94, z64, z72], true)
theorem f344_exact : ∀ i j : Nat, i < 12 → j < 16 →
    f344 i j = (target 3 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms f344_exact

def f444 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let a11 : Int := if i == 10 then 1 else 0
  let a12 : Int := if i == 11 then 1 else 0
  let a13 : Int := if i == 12 then 1 else 0
  let a14 : Int := if i == 13 then 1 else 0
  let a15 : Int := if i == 14 then 1 else 0
  let a16 : Int := if i == 15 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a17 : Int := (a3 + (a7)) % 2
  let a18 : Int := (a1 + (a9)) % 2
  let a19 : Int := (a11 + (a18)) % 2
  let a20 : Int := (a2 + (a14)) % 2
  let a21 : Int := (a4 + (a16)) % 2
  let a22 : Int := (a10 + (a18)) % 2
  let a23 : Int := (a4 + (a12)) % 2
  let a24 : Int := (a15 + (a21)) % 2
  let a25 : Int := (a4 + (a8)) % 2
  let a26 : Int := (a5 + (a25)) % 2
  let a27 : Int := (a11 + (a23)) % 2
  let a28 : Int := (a6 + (a17)) % 2
  let a29 : Int := (a5 + (a17)) % 2
  let a30 : Int := (a13 + (a20)) % 2
  let a31 : Int := (a15 + (a20)) % 2
  let a32 : Int := (a13 + (a21)) % 2
  let a33 : Int := (a10 + (a23)) % 2
  let a34 : Int := (a6 + (a25)) % 2
  let a35 : Int := (a25 + (a12)) % 2
  let a36 : Int := (a21 + (a35)) % 2
  let a37 : Int := (a21 + (a5)) % 2
  let a38 : Int := (a11 + (a37)) % 2
  let a39 : Int := (a36 + (a38)) % 2
  let a40 : Int := (a25 + (a10)) % 2
  let a41 : Int := (a13 + (a40)) % 2
  let a42 : Int := (a36 + (a41)) % 2
  let a43 : Int := (a37 + (a9)) % 2
  let a44 : Int := (a32 + (a43)) % 2
  let a45 : Int := (a41 + (a44)) % 2
  let a46 : Int := (a38 + (a44)) % 2
  let a47 : Int := (a23 + (a15)) % 2
  let a48 : Int := (a6 + (a47)) % 2
  let a49 : Int := (a36 + (a48)) % 2
  let a50 : Int := (a47 + (a7)) % 2
  let a51 : Int := (a27 + (a50)) % 2
  let a52 : Int := (a38 + (a51)) % 2
  let a53 : Int := (a48 + (a51)) % 2
  let a54 : Int := (a14 + (a6)) % 2
  let a55 : Int := (a10 + (a54)) % 2
  let a56 : Int := (a48 + (a55)) % 2
  let a57 : Int := (a41 + (a55)) % 2
  let a58 : Int := (a28 + (a22)) % 2
  let a59 : Int := (a2 + (a58)) % 2
  let a60 : Int := (a59 + (a55)) % 2
  let a61 : Int := (a44 + (a60)) % 2
  let a62 : Int := (a51 + (a60)) % 2
  let b17 : Int := (b5 + (b8)) % 2
  let b18 : Int := (b1 + (b3)) % 2
  let b19 : Int := (b9 + (b10)) % 2
  let b20 : Int := (b4 + (b17)) % 2
  let b21 : Int := (b13 + (b14)) % 2
  let b22 : Int := (b6 + (b21)) % 2
  let b23 : Int := (b13 + (b15)) % 2
  let b24 : Int := (b13 + (b16)) % 2
  let b25 : Int := (b12 + (b17)) % 2
  let b26 : Int := (b11 + (b18)) % 2
  let b27 : Int := (b2 + (b19)) % 2
  let b28 : Int := (b7 + (b18)) % 2
  let b29 : Int := (b6 + (b19)) % 2
  let b30 : Int := (b2 + (b21)) % 2
  let b31 : Int := (b7 + (b23)) % 2
  let b32 : Int := (b11 + (b23)) % 2
  let b33 : Int := (b4 + (b24)) % 2
  let b34 : Int := (b12 + (b24)) % 2
  let b35 : Int := (b24 + (b15)) % 2
  let b36 : Int := (b21 + (b35)) % 2
  let b37 : Int := (b24 + (b11)) % 2
  let b38 : Int := (b2 + (b37)) % 2
  let b39 : Int := (b36 + (b38)) % 2
  let b40 : Int := (b23 + (b6)) % 2
  let b41 : Int := (b12 + (b40)) % 2
  let b42 : Int := (b36 + (b41)) % 2
  let b43 : Int := (b37 + (b10)) % 2
  let b44 : Int := (b34 + (b43)) % 2
  let b45 : Int := (b41 + (b44)) % 2
  let b46 : Int := (b38 + (b44)) % 2
  let b47 : Int := (b21 + (b4)) % 2
  let b48 : Int := (b7 + (b47)) % 2
  let b49 : Int := (b36 + (b48)) % 2
  let b50 : Int := (b47 + (b3)) % 2
  let b51 : Int := (b30 + (b50)) % 2
  let b52 : Int := (b38 + (b51)) % 2
  let b53 : Int := (b48 + (b51)) % 2
  let b54 : Int := (b12 + (b8)) % 2
  let b55 : Int := (b31 + (b54)) % 2
  let b56 : Int := (b41 + (b55)) % 2
  let b57 : Int := (b48 + (b56)) % 2
  let b58 : Int := (b29 + (b28)) % 2
  let b59 : Int := (b5 + (b58)) % 2
  let b60 : Int := (b59 + (b56)) % 2
  let b61 : Int := (b44 + (b60)) % 2
  let b62 : Int := (b51 + (b60)) % 2
  let z1 : Int := a3 * b9
  let z2 : Int := a28 * b25
  let z3 : Int := a29 * b26
  let z4 : Int := a17 * b61
  let z5 : Int := a1 * b1
  let z6 : Int := a18 * b62
  let z7 : Int := a19 * b27
  let z8 : Int := a59 * b17
  let z9 : Int := a30 * b28
  let z10 : Int := a31 * b29
  let z11 : Int := a20 * b59
  let z12 : Int := a61 * b18
  let z13 : Int := a62 * b19
  let z14 : Int := a13 * b53
  let z15 : Int := a32 * b30
  let z16 : Int := a21 * b39
  let z17 : Int := a22 * b20
  let z18 : Int := a42 * b21
  let z19 : Int := a33 * b22
  let z20 : Int := a23 * b42
  let z21 : Int := a6 * b55
  let z22 : Int := a34 * b31
  let z23 : Int := a24 * b32
  let z24 : Int := a52 * b11
  let z25 : Int := a48 * b41
  let z26 : Int := a11 * b46
  let z27 : Int := a25 * b49
  let z28 : Int := a26 * b33
  let z29 : Int := a56 * b6
  let z30 : Int := a49 * b23
  let z31 : Int := a4 * b13
  let z32 : Int := a27 * b34
  let z33 : Int := a44 * b51
  let z34 : Int := a57 * b7
  let z35 : Int := a36 * b36
  let z36 : Int := a53 * b12
  let z37 : Int := a51 * b44
  let z38 : Int := a55 * b56
  let z39 : Int := a2 * b5
  let z40 : Int := a39 * b24
  let z41 : Int := a15 * b45
  let z42 : Int := a5 * b52
  let z43 : Int := a45 * b4
  let z44 : Int := a41 * b48
  let z45 : Int := a10 * b57
  let z46 : Int := a38 * b38
  let z47 : Int := a46 * b2
  let z48 : Int := (z31 + (z1)) % 2
  let z49 : Int := (z32 + (z1)) % 2
  let z50 : Int := (z23 + (z1)) % 2
  let z51 : Int := (z50 + (z30)) % 2
  let z52 : Int := (z24 + (z51)) % 2
  let z53 : Int := (z46 + (z42)) % 2
  let z54 : Int := (z3 + (z52)) % 2
  let z55 : Int := (z42 + (z52)) % 2
  let z56 : Int := (z17 + (z39)) % 2
  let z57 : Int := (z9 + (z39)) % 2
  let z58 : Int := (z5 + (z39)) % 2
  let z59 : Int := (z58 + (z48)) % 2
  let z60 : Int := (z6 + (z59)) % 2
  let z61 : Int := (z12 + (z59)) % 2
  let z62 : Int := (z55 + (z22)) % 2
  let z63 : Int := (z34 + (z22)) % 2
  let z64 : Int := (z57 + (z63)) % 2
  let z65 : Int := (z44 + (z14)) % 2
  let z66 : Int := (z63 + (z14)) % 2
  let z67 : Int := (z15 + (z66)) % 2
  let z68 : Int := (z18 + (z66)) % 2
  let z69 : Int := (z68 + (z19)) % 2
  let z70 : Int := (z29 + (z69)) % 2
  let z71 : Int := (z10 + (z70)) % 2
  let z72 : Int := (z30 + (z70)) % 2
  let z73 : Int := (z38 + (z72)) % 2
  let z74 : Int := (z67 + (z48)) % 2
  let z75 : Int := (z28 + (z48)) % 2
  let z76 : Int := (z40 + (z49)) % 2
  let z77 : Int := (z55 + (z76)) % 2
  let z78 : Int := (z43 + (z76)) % 2
  let z79 : Int := (z62 + (z75)) % 2
  let z80 : Int := (z78 + (z75)) % 2
  let z81 : Int := (z65 + (z45)) % 2
  let z82 : Int := (z19 + (z45)) % 2
  let z83 : Int := (z56 + (z80)) % 2
  let z84 : Int := (z82 + (z80)) % 2
  let z85 : Int := (z35 + (z20)) % 2
  let z86 : Int := (z84 + (z20)) % 2
  let z87 : Int := (z49 + (z86)) % 2
  let z88 : Int := (z53 + (z16)) % 2
  let z89 : Int := (z51 + (z16)) % 2
  let z90 : Int := (z47 + (z74)) % 2
  let z91 : Int := (z89 + (z74)) % 2
  let z92 : Int := (z72 + (z91)) % 2
  let z93 : Int := (z37 + (z41)) % 2
  let z94 : Int := (z92 + (z41)) % 2
  let z95 : Int := (z11 + (z94)) % 2
  let z96 : Int := (z81 + (z27)) % 2
  let z97 : Int := (z79 + (z27)) % 2
  let z98 : Int := (z73 + (z21)) % 2
  let z99 : Int := (z97 + (z21)) % 2
  let z100 : Int := (z4 + (z99)) % 2
  let z101 : Int := (z88 + (z26)) % 2
  let z102 : Int := (z87 + (z26)) % 2
  let z103 : Int := (z60 + (z102)) % 2
  let z104 : Int := (z69 + (z102)) % 2
  let z105 : Int := (z13 + (z90)) % 2
  let z106 : Int := (z104 + (z90)) % 2
  let z107 : Int := (z84 + (z106)) % 2
  let z108 : Int := (z33 + (z106)) % 2
  let z109 : Int := (z8 + (z36)) % 2
  let z110 : Int := (z77 + (z36)) % 2
  let z111 : Int := (z93 + (z110)) % 2
  let z112 : Int := (z99 + (z110)) % 2
  let z113 : Int := (z111 + (z101)) % 2
  let z114 : Int := (z108 + (z101)) % 2
  let z115 : Int := (z113 + (z96)) % 2
  let z116 : Int := (z85 + (z96)) % 2
  let z117 : Int := (z114 + (z116)) % 2
  let z118 : Int := (z25 + (z116)) % 2
  let z119 : Int := (z115 + (z118)) % 2
  let z120 : Int := (z98 + (z118)) % 2
  let z121 : Int := (z109 + (z83)) % 2
  let z122 : Int := (z103 + (z83)) % 2
  let z123 : Int := (z105 + (z71)) % 2
  let z124 : Int := (z95 + (z71)) % 2
  let z125 : Int := (z61 + (z64)) % 2
  let z126 : Int := (z124 + (z64)) % 2
  let z127 : Int := (z123 + (z7)) % 2
  let z128 : Int := (z122 + (z7)) % 2
  let z129 : Int := (z125 + (z54)) % 2
  let z130 : Int := (z100 + (z54)) % 2
  let z131 : Int := (z121 + (z2)) % 2
  let z132 : Int := (z130 + (z2)) % 2
  ([z59, z127, z129, z131, z132, z119, z97, z112, z128, z107, z117, z86, z126, z94, z91, z120], true)
theorem f444_exact : ∀ i j : Nat, i < 16 → j < 16 →
    f444 i j = (target 4 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms f444_exact

def fsym (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let a11 : Int := (a9 + (a10)) % 2
  let a12 : Int := (a5 + (a6)) % 2
  let a13 : Int := (a1 + (a3)) % 2
  let a14 : Int := (a6 + (a7)) % 2
  let a15 : Int := (a3 + (a8)) % 2
  let a16 : Int := (a4 + (a10)) % 2
  let a17 : Int := (a2 + (a6)) % 2
  let a18 : Int := (a7 + (a9)) % 2
  let a19 : Int := (a7 + (a11)) % 2
  let a20 : Int := (a2 + (a14)) % 2
  let a21 : Int := (a4 + (a9)) % 2
  let a22 : Int := (a4 + (a19)) % 2
  let a23 : Int := (a15 + (a21)) % 2
  let a24 : Int := (a7 + (a16)) % 2
  let a25 : Int := (a13 + (a17)) % 2
  let a26 : Int := (a15 + (a17)) % 2
  let a27 : Int := (a21 + (a25)) % 2
  let a28 : Int := (a15 + (a27)) % 2
  let a29 : Int := (a12 + (a20)) % 2
  let a30 : Int := (a4 + (a18)) % 2
  let a31 : Int := (a5 + (a20)) % 2
  let a32 : Int := (a24 + (a29)) % 2
  let a33 : Int := (a27 + (a32)) % 2
  let a34 : Int := (a18 + (a3)) % 2
  let a35 : Int := (a14 + (a34)) % 2
  let a36 : Int := (a27 + (a35)) % 2
  let a37 : Int := (a29 + (a35)) % 2
  let a38 : Int := (a24 + (a35)) % 2
  let b11 : Int := (b3 + (b9)) % 2
  let b12 : Int := (b2 + (b10)) % 2
  let b13 : Int := (b2 + (b6)) % 2
  let b14 : Int := (b2 + (b4)) % 2
  let b15 : Int := (b2 + (b5)) % 2
  let b16 : Int := (b3 + (b6)) % 2
  let b17 : Int := (b3 + (b4)) % 2
  let b18 : Int := (b2 + (b7)) % 2
  let b19 : Int := (b4 + (b9)) % 2
  let b20 : Int := (b1 + (b2)) % 2
  let b21 : Int := (b4 + (b7)) % 2
  let b22 : Int := (b5 + (b13)) % 2
  let b23 : Int := (b1 + (b3)) % 2
  let b24 : Int := (b10 + (b19)) % 2
  let b25 : Int := (b7 + (b22)) % 2
  let b26 : Int := (b17 + (b25)) % 2
  let b27 : Int := (b11 + (b26)) % 2
  let b28 : Int := (b16 + (b9)) % 2
  let b29 : Int := (b8 + (b28)) % 2
  let b30 : Int := (b14 + (b29)) % 2
  let b31 : Int := (b18 + (b29)) % 2
  let b32 : Int := (b14 + (b31)) % 2
  let b33 : Int := (b24 + (b21)) % 2
  let b34 : Int := (b2 + (b33)) % 2
  let b35 : Int := (b22 + (b33)) % 2
  let b36 : Int := (b3 + (b33)) % 2
  let b37 : Int := (b36 + (b20)) % 2
  let b38 : Int := (b18 + (b37)) % 2
  let b39 : Int := (b35 + (b37)) % 2
  let b40 : Int := (b33 + (b14)) % 2
  let b41 : Int := (b6 + (b40)) % 2
  let z1 : Int := a4 * b38
  let z2 : Int := a23 * b11
  let z3 : Int := a24 * b34
  let z4 : Int := a11 * b12
  let z5 : Int := a33 * b2
  let z6 : Int := a9 * b31
  let z7 : Int := a37 * b13
  let z8 : Int := a25 * b14
  let z9 : Int := a12 * b15
  let z10 : Int := a6 * b32
  let z11 : Int := a26 * b16
  let z12 : Int := a27 * b17
  let z13 : Int := a2 * b39
  let z14 : Int := a32 * b18
  let z15 : Int := a7 * b35
  let z16 : Int := a38 * b19
  let z17 : Int := a28 * b3
  let z18 : Int := a13 * b20
  let z19 : Int := a14 * b27
  let z20 : Int := a15 * b29
  let z21 : Int := a16 * b18
  let z22 : Int := a29 * b25
  let z23 : Int := a30 * b21
  let z24 : Int := a17 * b26
  let z25 : Int := a18 * b41
  let z26 : Int := a19 * b14
  let z27 : Int := a35 * b30
  let z28 : Int := a31 * b22
  let z29 : Int := a20 * b21
  let z30 : Int := a36 * b23
  let z31 : Int := a21 * b36
  let z32 : Int := a22 * b24
  let z33 : Int := (z24 + (z29)) % 2
  let z34 : Int := (z30 + (z17)) % 2
  let z35 : Int := (z12 + (z17)) % 2
  let z36 : Int := (z7 + (z5)) % 2
  let z37 : Int := (z3 + (z21)) % 2
  let z38 : Int := (z14 + (z21)) % 2
  let z39 : Int := (z22 + (z28)) % 2
  let z40 : Int := (z29 + (z39)) % 2
  let z41 : Int := (z38 + (z39)) % 2
  let z42 : Int := (z5 + (z41)) % 2
  let z43 : Int := (z19 + (z15)) % 2
  let z44 : Int := (z40 + (z43)) % 2
  let z45 : Int := (z16 + (z43)) % 2
  let z46 : Int := (z29 + (z35)) % 2
  let z47 : Int := (z8 + (z35)) % 2
  let z48 : Int := (z42 + (z47)) % 2
  let z49 : Int := (z45 + (z48)) % 2
  let z50 : Int := (z49 + (z32)) % 2
  let z51 : Int := (z50 + (z4)) % 2
  let z52 : Int := (z46 + (z51)) % 2
  let z53 : Int := (z32 + (z26)) % 2
  let z54 : Int := (z50 + (z37)) % 2
  let z55 : Int := (z53 + (z37)) % 2
  let z56 : Int := (z4 + (z55)) % 2
  let z57 : Int := (z55 + (z23)) % 2
  let z58 : Int := (z15 + (z57)) % 2
  let z59 : Int := (z31 + (z57)) % 2
  let z60 : Int := (z1 + (z59)) % 2
  let z61 : Int := (z51 + (z59)) % 2
  let z62 : Int := (z55 + (z61)) % 2
  let z63 : Int := (z6 + (z61)) % 2
  let z64 : Int := (z41 + (z9)) % 2
  let z65 : Int := (z28 + (z9)) % 2
  let z66 : Int := (z19 + (z65)) % 2
  let z67 : Int := (z36 + (z65)) % 2
  let z68 : Int := (z66 + (z33)) % 2
  let z69 : Int := (z42 + (z33)) % 2
  let z70 : Int := (z13 + (z69)) % 2
  let z71 : Int := (z23 + (z69)) % 2
  let z72 : Int := (z54 + (z25)) % 2
  let z73 : Int := (z58 + (z25)) % 2
  let z74 : Int := (z21 + (z73)) % 2
  let z75 : Int := (z67 + (z73)) % 2
  let z76 : Int := (z71 + (z75)) % 2
  let z77 : Int := (z17 + (z76)) % 2
  let z78 : Int := (z11 + (z76)) % 2
  let z79 : Int := (z5 + (z70)) % 2
  let z80 : Int := (z34 + (z70)) % 2
  let z81 : Int := (z68 + (z10)) % 2
  let z82 : Int := (z27 + (z10)) % 2
  let z83 : Int := (z72 + (z63)) % 2
  let z84 : Int := (z82 + (z63)) % 2
  let z85 : Int := (z26 + (z60)) % 2
  let z86 : Int := (z80 + (z60)) % 2
  let z87 : Int := (z47 + (z86)) % 2
  let z88 : Int := (z18 + (z86)) % 2
  let z89 : Int := (z77 + (z84)) % 2
  let z90 : Int := (z20 + (z84)) % 2
  let z91 : Int := (z48 + (z78)) % 2
  let z92 : Int := (z90 + (z78)) % 2
  let z93 : Int := (z92 + (z2)) % 2
  let z94 : Int := (z62 + (z2)) % 2
  ([z87, z75, z89, z52, z79, z64, z81, z44, z88, z91, z93, z94, z85, z74, z83, z56], true)
theorem fsym_exact : ∀ i j : Nat, i < 10 → j < 10 →
    fsym i j = (target 4 4 4 true 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms fsym_exact

def m244 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a9 : Int := a1 + (-a3)
  let a10 : Int := a2 + (-a6)
  let a11 : Int := a3 + (-a4)
  let a12 : Int := a6 + (-a8)
  let a13 : Int := a5 + (a10)
  let a14 : Int := a7 + (a9)
  let a15 : Int := a5 + (-a6)
  let a16 : Int := a8 + (a10)
  let a17 : Int := a11 + (-a7)
  let a18 : Int := a11 + (-a15)
  let a19 : Int := a8 + (a17)
  let a20 : Int := a19 + (-a18)
  let a21 : Int := a16 + (-a4)
  let a22 : Int := a1 + (-a13)
  let a23 : Int := a3 + (-a7)
  let a24 : Int := a4 + (a9)
  let a25 : Int := a9 + (-a12)
  let a26 : Int := a14 + (-a5)
  let b17 : Int := b13 + (-b14)
  let b18 : Int := b6 + (-b17)
  let b19 : Int := b12 + (b16)
  let b20 : Int := b19 + (-b13)
  let b21 : Int := b2 + (b10)
  let b22 : Int := b21 + (-b9)
  let b23 : Int := b4 + (b8)
  let b24 : Int := b23 + (-b5)
  let b25 : Int := b3 + (b11)
  let b26 : Int := b25 + (-b4)
  let b27 : Int := b17 + (-b15)
  let b28 : Int := b11 + (-b27)
  let b29 : Int := b26 + (-b27)
  let b30 : Int := b6 + (b7)
  let b31 : Int := b30 + (-b8)
  let b32 : Int := b6 + (b28)
  let b33 : Int := b25 + (-b24)
  let b34 : Int := b6 + (b14)
  let b35 : Int := b21 + (-b20)
  let b36 : Int := b1 + (-b24)
  let b37 : Int := b29 + (b31)
  let b38 : Int := b23 + (-b18)
  let b39 : Int := b26 + (-b12)
  let b40 : Int := b1 + (-b22)
  let b41 : Int := b13 + (-b16)
  let b42 : Int := b9 + (-b10)
  let b43 : Int := b42 + (-b28)
  let z1 : Int := a12 * b32
  let z2 : Int := a20 * b11
  let z3 : Int := a18 * b26
  let z4 : Int := a2 * b31
  let z5 : Int := a15 * b33
  let z6 : Int := a8 * b34
  let z7 : Int := a21 * b17
  let z8 : Int := a13 * b24
  let z9 : Int := a22 * b4
  let z10 : Int := a17 * b20
  let z11 : Int := a23 * b35
  let z12 : Int := a5 * b36
  let z13 : Int := a6 * b37
  let z14 : Int := a16 * b18
  let z15 : Int := a24 * b29
  let z16 : Int := a10 * b38
  let z17 : Int := a7 * b9
  let z18 : Int := a11 * b39
  let z19 : Int := a2 * b5
  let z20 : Int := a14 * b22
  let z21 : Int := a1 * b40
  let z22 : Int := a19 * b41
  let z23 : Int := a25 * b28
  let z24 : Int := a9 * b43
  let z25 : Int := a26 * b2
  let z26 : Int := a4 * b19
  let z27 : Int := z20 + (z17)
  let z28 : Int := z8 + (z19)
  let z29 : Int := z6 + (-z14)
  let z30 : Int := z6 + (z1)
  let z31 : Int := z11 + (z10)
  let z32 : Int := z30 + (z23)
  let z33 : Int := z16 + (-z29)
  let z34 : Int := z29 + (-z7)
  let z35 : Int := z31 + (z26)
  let z36 : Int := z9 + (z33)
  let z37 : Int := z28 + (-z33)
  let z38 : Int := z35 + (z27)
  let z39 : Int := z24 + (z32)
  let z40 : Int := z5 + (z37)
  let z41 : Int := z3 + (z40)
  let z42 : Int := z36 + (z41)
  let z43 : Int := z19 + (z21)
  let z44 : Int := z43 + (z38)
  let z45 : Int := z12 + (z17)
  let z46 : Int := z45 + (z37)
  let z47 : Int := z38 + (-z34)
  let z48 : Int := z47 + (z39)
  let z49 : Int := z27 + (-z25)
  let z50 : Int := z49 + (z39)
  let z51 : Int := z4 + (z15)
  let z52 : Int := z51 + (-z32)
  let z53 : Int := z52 + (z34)
  let z54 : Int := z53 + (z42)
  let z55 : Int := z13 + (-z2)
  let z56 : Int := z55 + (-z30)
  let z57 : Int := z56 + (z40)
  let z58 : Int := z26 + (-z18)
  let z59 : Int := z58 + (z42)
  let z60 : Int := z41 + (-z18)
  let z61 : Int := z60 + (-z22)
  let z62 : Int := z61 + (-z10)
  ([z44, z48, z54, z59, z46, z50, z57, z62], true)
theorem m244_exact : ∀ i j : Nat, i < 8 → j < 16 →
    m244 i j = (target 2 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms m244_exact

def m333 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let a10 : Int := a3 + (-a6)
  let a11 : Int := a1 + (-a10)
  let a12 : Int := a2 + (a11)
  let a13 : Int := a12 + (-a6)
  let a14 : Int := a13 + (-a9)
  let a15 : Int := a12 + (-a5)
  let a16 : Int := a15 + (-a4)
  let a17 : Int := a16 + (-a7)
  let a18 : Int := a14 + (-a2)
  let a19 : Int := a8 + (a14)
  let a20 : Int := a17 + (-a8)
  let a21 : Int := a11 + (-a7)
  let a22 : Int := a21 + (-a4)
  let b10 : Int := b1 + (-b4)
  let b11 : Int := b6 + (b9)
  let b12 : Int := b3 + (b10)
  let b13 : Int := b1 + (b7)
  let b14 : Int := b10 + (-b11)
  let b15 : Int := b8 + (b13)
  let b16 : Int := b15 + (-b14)
  let b17 : Int := b16 + (-b4)
  let b18 : Int := b3 + (b9)
  let b19 : Int := b2 + (b15)
  let b20 : Int := b17 + (-b6)
  let b21 : Int := b1 + (b3)
  let b22 : Int := b5 + (b16)
  let b23 : Int := b12 + (-b6)
  let z1 : Int := a12 * b16
  let z2 : Int := a17 * b12
  let z3 : Int := a1 * b18
  let z4 : Int := a8 * b5
  let z5 : Int := a1 * b19
  let z6 : Int := a18 * b11
  let z7 : Int := a19 * b6
  let z8 : Int := a9 * b7
  let z9 : Int := a20 * b4
  let z10 : Int := a11 * b14
  let z11 : Int := a9 * b8
  let z12 : Int := a13 * b20
  let z13 : Int := a6 * b8
  let z14 : Int := a16 * b21
  let z15 : Int := a4 * b2
  let z16 : Int := a7 * b2
  let z17 : Int := a7 * b3
  let z18 : Int := a10 * b13
  let z19 : Int := a14 * b17
  let z20 : Int := a22 * b10
  let z21 : Int := a2 * b22
  let z22 : Int := a5 * b5
  let z23 : Int := a15 * b23
  let z24 : Int := z12 + (z14)
  let z25 : Int := z6 + (-z19)
  let z26 : Int := z25 + (-z11)
  let z27 : Int := z8 + (-z26)
  let z28 : Int := z12 + (-z27)
  let z29 : Int := z17 + (z28)
  let z30 : Int := z20 + (-z10)
  let z31 : Int := z18 + (z10)
  let z32 : Int := z1 + (-z13)
  let z33 : Int := z29 + (z2)
  let z34 : Int := z31 + (z32)
  let z35 : Int := z30 + (-z33)
  let z36 : Int := z34 + (-z27)
  let z37 : Int := z32 + (-z24)
  let z38 : Int := z37 + (-z35)
  let z39 : Int := z24 + (-z9)
  let z40 : Int := z39 + (z26)
  let z41 : Int := z40 + (-z33)
  let z42 : Int := z5 + (z21)
  let z43 : Int := z42 + (-z34)
  let z44 : Int := z13 + (z15)
  let z45 : Int := z44 + (z22)
  let z46 : Int := z4 + (z11)
  let z47 : Int := z46 + (z16)
  let z48 : Int := z3 + (-z28)
  let z49 : Int := z23 + (z35)
  let z50 : Int := z7 + (-z6)
  let z51 : Int := z50 + (z29)
  ([z36, z43, z48, z38, z45, z49, z41, z47, z51], true)
theorem m333_exact : ∀ i j : Nat, i < 9 → j < 9 →
    m333 i j = (target 3 3 3 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms m333_exact

def m344 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let a11 : Int := if i == 10 then 1 else 0
  let a12 : Int := if i == 11 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a13 : Int := a1 + (a3)
  let a14 : Int := a2 + (a4)
  let a15 : Int := a5 + (a6)
  let a16 : Int := a5 + (a7)
  let a17 : Int := a5 + (a10)
  let a18 : Int := a7 + (a17)
  let a19 : Int := a8 + (a15)
  let a20 : Int := a8 + (a17)
  let a21 : Int := a9 + (a10)
  let a22 : Int := a10 + (a12)
  let a23 : Int := a11 + (-a18)
  let a24 : Int := a12 + (a17)
  let a25 : Int := a12 + (a18)
  let a26 : Int := a12 + (a21)
  let a27 : Int := a12 + (-a23)
  let a28 : Int := a13 + (a21)
  let a29 : Int := a13 + (a26)
  let a30 : Int := -a14 + (a15)
  let a31 : Int := -a14 + (a19)
  let a32 : Int := a15 + (-a2)
  let a33 : Int := a19 + (-a2)
  let a34 : Int := a21 + (a1)
  let a35 : Int := a24 + (-a8)
  let a36 : Int := a26 + (a1)
  let a37 : Int := a28 + (a11)
  let a38 : Int := a29 + (a11)
  let a39 : Int := a31 + (a3)
  let a40 : Int := a31 + (a7)
  let a41 : Int := a32 + (a3)
  let a42 : Int := a32 + (a7)
  let a43 : Int := a34 + (-a4)
  let a44 : Int := a36 + (a4)
  let b17 : Int := b1 + (b4)
  let b18 : Int := -b2 + (b6)
  let b19 : Int := -b4 + (b8)
  let b20 : Int := -b5 + (b13)
  let b21 : Int := -b6 + (b14)
  let b22 : Int := -b10 + (b14)
  let b23 : Int := b12 + (b16)
  let b24 : Int := b13 + (b16)
  let b25 : Int := -b14 + (b15)
  let b26 : Int := b15 + (-b21)
  let b27 : Int := b16 + (b20)
  let b28 : Int := -b18 + (b22)
  let b29 : Int := b21 + (b3)
  let b30 : Int := b23 + (-b4)
  let b31 : Int := b26 + (-b7)
  let b32 : Int := b27 + (-b8)
  let b33 : Int := b28 + (b30)
  let b34 : Int := b29 + (b30)
  let b35 : Int := b33 + (b17)
  let b36 : Int := b34 + (-b10)
  let b37 : Int := b34 + (-b11)
  let b38 : Int := b35 + (-b12)
  let b39 : Int := b37 + (b31)
  let b40 : Int := b38 + (-b9)
  let b41 : Int := b39 + (-b32)
  let b42 : Int := b39 + (-b30)
  let b43 : Int := b40 + (-b24)
  let b44 : Int := b41 + (-b12)
  let b45 : Int := -b43 + (b28)
  let b46 : Int := b43 + (b25)
  let b47 : Int := b44 + (-b9)
  let b48 : Int := -b45 + (b42)
  let b49 : Int := b46 + (b10)
  let b50 : Int := b49 + (-b11)
  let z1 : Int := a29 * b38
  let z2 : Int := a34 * -b30
  let z3 : Int := a13 * b36
  let z4 : Int := a35 * b15
  let z5 : Int := a16 * b47
  let z6 : Int := a1 * b33
  let z7 : Int := a19 * b5
  let z8 : Int := -a40 * b46
  let z9 : Int := -a31 * b43
  let z10 : Int := a14 * b6
  let z11 : Int := a5 * b48
  let z12 : Int := -a42 * b41
  let z13 : Int := a2 * b8
  let z14 : Int := a28 * b34
  let z15 : Int := a43 * -b21
  let z16 : Int := a15 * b7
  let z17 : Int := a18 * b44
  let z18 : Int := a10 * -b19
  let z19 : Int := a20 * -b20
  let z20 : Int := a13 * b35
  let z21 : Int := a37 * b12
  let z22 : Int := -a41 * b37
  let z23 : Int := a24 * -b45
  let z24 : Int := -a33 * -b27
  let z25 : Int := a26 * b1
  let z26 : Int := -a30 * b26
  let z27 : Int := a16 * b50
  let z28 : Int := a17 * b42
  let z29 : Int := -a23 * b11
  let z30 : Int := a27 * b9
  let z31 : Int := -a32 * b39
  let z32 : Int := a21 * b3
  let z33 : Int := a25 * b49
  let z34 : Int := a22 * -b18
  let z35 : Int := a36 * b28
  let z36 : Int := -a39 * b40
  let z37 : Int := a44 * b16
  let z38 : Int := a38 * b10
  let z39 : Int := z1 + (-z35)
  let z40 : Int := z39 + (-z25)
  let z41 : Int := z33 + (-z34)
  let z42 : Int := z41 + (-z23)
  let z43 : Int := z17 + (z18)
  let z44 : Int := z43 + (-z28)
  let z45 : Int := -z27 + (z11)
  let z46 : Int := -z4 + (z42)
  let z47 : Int := -z5 + (z11)
  let z48 : Int := z47 + (z44)
  let z49 : Int := -z20 + (z6)
  let z50 : Int := -z14 + (-z2)
  let z51 : Int := z50 + (z32)
  let z52 : Int := z3 + (-z6)
  let z53 : Int := z52 + (z51)
  let z54 : Int := z37 + (-z40)
  let z55 : Int := z36 + (z24)
  let z56 : Int := z55 + (-z9)
  let z57 : Int := z56 + (z7)
  let z58 : Int := z57 + (-z54)
  let z59 : Int := -z53 + (z10)
  let z60 : Int := z59 + (z15)
  let z61 : Int := z22 + (-z51)
  let z62 : Int := z61 + (-z31)
  let z63 : Int := z62 + (z16)
  let z64 : Int := z63 + (z26)
  let z65 : Int := z64 + (z15)
  let z66 : Int := -z49 + (z13)
  let z67 : Int := z66 + (z54)
  let z68 : Int := z48 + (-z19)
  let z69 : Int := z68 + (z7)
  let z70 : Int := z8 + (z46)
  let z71 : Int := z70 + (-z26)
  let z72 : Int := z71 + (z10)
  let z73 : Int := z72 + (-z9)
  let z74 : Int := z45 + (z46)
  let z75 : Int := z74 + (z16)
  let z76 : Int := -z12 + (-z44)
  let z77 : Int := z76 + (z19)
  let z78 : Int := z77 + (z13)
  let z79 : Int := z78 + (z31)
  let z80 : Int := z79 + (z24)
  let z81 : Int := -z30 + (z25)
  let z82 : Int := z81 + (-z23)
  let z83 : Int := z82 + (z48)
  let z84 : Int := z38 + (z35)
  let z85 : Int := z84 + (-z34)
  let z86 : Int := z85 + (z53)
  let z87 : Int := -z29 + (z32)
  let z88 : Int := z87 + (-z28)
  let z89 : Int := z88 + (z42)
  let z90 : Int := z89 + (z45)
  let z91 : Int := z21 + (z2)
  let z92 : Int := z91 + (-z18)
  let z93 : Int := z92 + (z40)
  let z94 : Int := z93 + (z49)
  ([z58, z60, z65, z67, z69, z73, z75, z80, z83, z86, z90, z94], true)
theorem m344_exact : ∀ i j : Nat, i < 12 → j < 16 →
    m344 i j = (target 3 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms m344_exact

def m444 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let a11 : Int := if i == 10 then 1 else 0
  let a12 : Int := if i == 11 then 1 else 0
  let a13 : Int := if i == 12 then 1 else 0
  let a14 : Int := if i == 13 then 1 else 0
  let a15 : Int := if i == 14 then 1 else 0
  let a16 : Int := if i == 15 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let b11 : Int := if j == 10 then 1 else 0
  let b12 : Int := if j == 11 then 1 else 0
  let b13 : Int := if j == 12 then 1 else 0
  let b14 : Int := if j == 13 then 1 else 0
  let b15 : Int := if j == 14 then 1 else 0
  let b16 : Int := if j == 15 then 1 else 0
  let a17 : Int := a2 + (-a6)
  let a18 : Int := a3 + (-a11)
  let a19 : Int := a5 + (-a6)
  let a20 : Int := a2 + (a19)
  let a21 : Int := a1 + (-a20)
  let a22 : Int := a6 + (-a8)
  let a23 : Int := a8 + (a16)
  let a24 : Int := a4 + (-a23)
  let a25 : Int := a17 + (-a24)
  let a26 : Int := a9 + (-a18)
  let a27 : Int := a1 + (-a26)
  let a28 : Int := a10 + (-a14)
  let a29 : Int := a26 + (-a25)
  let a30 : Int := a27 + (-a24)
  let a31 : Int := a12 + (-a23)
  let a32 : Int := a6 + (a31)
  let a33 : Int := a13 + (-a14)
  let a34 : Int := a10 + (a33)
  let a35 : Int := a9 + (-a34)
  let a36 : Int := a13 + (a15)
  let a37 : Int := a14 + (-a25)
  let a38 : Int := a18 + (-a37)
  let a39 : Int := a28 + (-a32)
  let a40 : Int := a16 + (-a25)
  let a41 : Int := a3 + (-a40)
  let a42 : Int := a7 + (-a41)
  let a43 : Int := a22 + (a41)
  let a44 : Int := a30 + (a31)
  let a45 : Int := a29 + (-a32)
  let a46 : Int := a43 + (a45)
  let a47 : Int := a46 + (-a36)
  let a48 : Int := a12 + (a47)
  let a49 : Int := a7 + (-a48)
  let a50 : Int := a5 + (a49)
  let a51 : Int := a49 + (a29)
  let a52 : Int := a21 + (-a51)
  let a53 : Int := a33 + (-a51)
  let a54 : Int := a47 + (a16)
  let a55 : Int := a38 + (-a39)
  let a56 : Int := a38 + (-a53)
  let b17 : Int := b2 + (-b10)
  let b18 : Int := b3 + (-b4)
  let b19 : Int := b4 + (-b12)
  let b20 : Int := b5 + (b13)
  let b21 : Int := b6 + (b13)
  let b22 : Int := b7 + (b15)
  let b23 : Int := b8 + (-b20)
  let b24 : Int := b9 + (-b10)
  let b25 : Int := b2 + (b24)
  let b26 : Int := b1 + (-b25)
  let b27 : Int := b11 + (-b12)
  let b28 : Int := b13 + (-b16)
  let b29 : Int := b21 + (b23)
  let b30 : Int := b29 + (-b26)
  let b31 : Int := b8 + (-b30)
  let b32 : Int := b30 + (b19)
  let b33 : Int := b14 + (-b28)
  let b34 : Int := b24 + (-b33)
  let b35 : Int := b12 + (-b34)
  let b36 : Int := b15 + (b28)
  let b37 : Int := b27 + (b36)
  let b38 : Int := b9 + (b37)
  let b39 : Int := b13 + (-b37)
  let b40 : Int := b22 + (-b16)
  let b41 : Int := b23 + (-b40)
  let b42 : Int := b18 + (-b41)
  let b43 : Int := b1 + (b42)
  let b44 : Int := b32 + (b43)
  let b45 : Int := b20 + (-b42)
  let b46 : Int := b21 + (-b44)
  let b47 : Int := b25 + (b46)
  let b48 : Int := b16 + (b34)
  let b49 : Int := b35 + (b44)
  let b50 : Int := b3 + (-b49)
  let b51 : Int := b2 + (b50)
  let b52 : Int := b22 + (b50)
  let b53 : Int := b40 + (b46)
  let b54 : Int := b47 + (-b39)
  let b55 : Int := b17 + (-b54)
  let b56 : Int := b6 + (b55)
  let b57 : Int := b7 + (-b55)
  let z1 : Int := a1 * b1
  let z2 : Int := a2 * b20
  let z3 : Int := a5 * b43
  let z4 : Int := a17 * -b45
  let z5 : Int := a19 * -b41
  let z6 : Int := a20 * b42
  let z7 : Int := a21 * b18
  let z8 : Int := a3 * b38
  let z9 : Int := a43 * b36
  let z10 : Int := a7 * b9
  let z11 : Int := a22 * b13
  let z12 : Int := -a40 * -b39
  let z13 : Int := a41 * b37
  let z14 : Int := -a42 * b27
  let z15 : Int := a9 * b19
  let z16 : Int := a10 * b8
  let z17 : Int := a13 * -b32
  let z18 : Int := a28 * b31
  let z19 : Int := a35 * b26
  let z20 : Int := a34 * -b30
  let z21 : Int := a33 * -b29
  let z22 : Int := a18 * -b54
  let z23 : Int := a55 * b7
  let z24 : Int := a56 * b17
  let z25 : Int := -a39 * b6
  let z26 : Int := -a37 * b56
  let z27 : Int := a38 * b55
  let z28 : Int := a53 * -b57
  let z29 : Int := a12 * b48
  let z30 : Int := a46 * b24
  let z31 : Int := a48 * -b35
  let z32 : Int := a36 * b12
  let z33 : Int := a47 * b34
  let z34 : Int := a16 * b16
  let z35 : Int := a54 * -b33
  let z36 : Int := -a26 * -b47
  let z37 : Int := -a45 * b40
  let z38 : Int := a49 * b25
  let z39 : Int := a32 * b21
  let z40 : Int := a25 * b44
  let z41 : Int := -a29 * -b46
  let z42 : Int := -a51 * -b53
  let z43 : Int := a27 * b49
  let z44 : Int := a44 * -b51
  let z45 : Int := a50 * b3
  let z46 : Int := -a31 * b22
  let z47 : Int := a24 * -b52
  let z48 : Int := a30 * -b50
  let z49 : Int := a52 * b2
  let z50 : Int := z33 + (z32)
  let z51 : Int := z50 + (z29)
  let z52 : Int := -z31 + (z51)
  let z53 : Int := -z13 + (z12)
  let z54 : Int := z53 + (-z11)
  let z55 : Int := z9 + (z54)
  let z56 : Int := z37 + (z52)
  let z57 : Int := z56 + (-z55)
  let z58 : Int := -z34 + (-z32)
  let z59 : Int := z36 + (-z57)
  let z60 : Int := z22 + (-z59)
  let z61 : Int := -z27 + (z60)
  let z62 : Int := z61 + (z24)
  let z63 : Int := -z41 + (z57)
  let z64 : Int := z38 + (z58)
  let z65 : Int := z64 + (z63)
  let z66 : Int := z30 + (z29)
  let z67 : Int := z20 + (z16)
  let z68 : Int := -z18 + (-z58)
  let z69 : Int := z68 + (z67)
  let z70 : Int := z26 + (z62)
  let z71 : Int := z8 + (z54)
  let z72 : Int := z40 + (-z66)
  let z73 : Int := z72 + (-z70)
  let z74 : Int := z73 + (z71)
  let z75 : Int := z10 + (-z11)
  let z76 : Int := z65 + (z74)
  let z77 : Int := z76 + (-z75)
  let z78 : Int := -z21 + (z66)
  let z79 : Int := z39 + (z63)
  let z80 : Int := z79 + (z74)
  let z81 : Int := -z25 + (z24)
  let z82 : Int := z81 + (z80)
  let z83 : Int := z42 + (z65)
  let z84 : Int := -z14 + (z12)
  let z85 : Int := z84 + (z83)
  let z86 : Int := z45 + (z46)
  let z87 : Int := z35 + (-z51)
  let z88 : Int := z87 + (-z77)
  let z89 : Int := -z6 + (z2)
  let z90 : Int := z4 + (z89)
  let z91 : Int := -z48 + (z46)
  let z92 : Int := z5 + (z55)
  let z93 : Int := z47 + (z59)
  let z94 : Int := z43 + (z91)
  let z95 : Int := z94 + (-z93)
  let z96 : Int := -z44 + (z80)
  let z97 : Int := z96 + (-z91)
  let z98 : Int := z1 + (z71)
  let z99 : Int := z98 + (z2)
  let z100 : Int := z70 + (z93)
  let z101 : Int := z100 + (z97)
  let z102 : Int := -z7 + (z89)
  let z103 : Int := z102 + (z92)
  let z104 : Int := z103 + (z95)
  let z105 : Int := z3 + (z75)
  let z106 : Int := z105 + (z90)
  let z107 : Int := -z49 + (z88)
  let z108 : Int := z107 + (z97)
  let z109 : Int := z85 + (z86)
  let z110 : Int := z83 + (z86)
  let z111 : Int := z110 + (z90)
  let z112 : Int := z111 + (z92)
  let z113 : Int := z19 + (z67)
  let z114 : Int := z113 + (z78)
  let z115 : Int := z114 + (z82)
  let z116 : Int := -z23 + (z60)
  let z117 : Int := z15 + (z52)
  let z118 : Int := z117 + (z16)
  let z119 : Int := z69 + (z77)
  let z120 : Int := z119 + (z78)
  let z121 : Int := z28 + (z62)
  let z122 : Int := z121 + (-z85)
  let z123 : Int := -z17 + (z69)
  ([z99, z101, z95, z104, z106, z108, z109, z112, z115, z82, z116, z118, z120, -z88, z122, z123], true)
theorem m444_exact : ∀ i j : Nat, i < 16 → j < 16 →
    m444 i j = (target 4 4 4 false 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms m444_exact

def q444 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 2 else 0
  let a2 : Int := if i == 1 then 2 else 0
  let a3 : Int := if i == 2 then 2 else 0
  let a4 : Int := if i == 3 then 2 else 0
  let a5 : Int := if i == 4 then 2 else 0
  let a6 : Int := if i == 5 then 2 else 0
  let a7 : Int := if i == 6 then 2 else 0
  let a8 : Int := if i == 7 then 2 else 0
  let a9 : Int := if i == 8 then 2 else 0
  let a10 : Int := if i == 9 then 2 else 0
  let a11 : Int := if i == 10 then 2 else 0
  let a12 : Int := if i == 11 then 2 else 0
  let a13 : Int := if i == 12 then 2 else 0
  let a14 : Int := if i == 13 then 2 else 0
  let a15 : Int := if i == 14 then 2 else 0
  let a16 : Int := if i == 15 then 2 else 0
  let b1 : Int := if j == 0 then 2 else 0
  let b2 : Int := if j == 1 then 2 else 0
  let b3 : Int := if j == 2 then 2 else 0
  let b4 : Int := if j == 3 then 2 else 0
  let b5 : Int := if j == 4 then 2 else 0
  let b6 : Int := if j == 5 then 2 else 0
  let b7 : Int := if j == 6 then 2 else 0
  let b8 : Int := if j == 7 then 2 else 0
  let b9 : Int := if j == 8 then 2 else 0
  let b10 : Int := if j == 9 then 2 else 0
  let b11 : Int := if j == 10 then 2 else 0
  let b12 : Int := if j == 11 then 2 else 0
  let b13 : Int := if j == 12 then 2 else 0
  let b14 : Int := if j == 13 then 2 else 0
  let b15 : Int := if j == 14 then 2 else 0
  let b16 : Int := if j == 15 then 2 else 0
  let a17 : Int := a1 + (a4)
  let a18 : Int := a2 + (a7)
  let a19 : Int := a5 + (a8)
  let a20 : Int := a9 + (a12)
  let a21 : Int := a2 + (a14)
  let a22 : Int := a7 + (-a15)
  let a23 : Int := a2 + (a17)
  let a24 : Int := a19 + (-a7)
  let a25 : Int := a11 + (-a20)
  let a26 : Int := a10 + (a20)
  let a27 : Int := a21 + (-a6)
  let a28 : Int := a21 + (-a10)
  let a29 : Int := a22 + (-a3)
  let a30 : Int := a11 + (-a22)
  let a31 : Int := (a17 + (a19)) / 2
  let a32 : Int := a30 + (-a28)
  let a33 : Int := a2 + (a31)
  let a34 : Int := a31 + (-a9)
  let a35 : Int := a31 + (-a7)
  let a36 : Int := a17 + (-a31)
  let a37 : Int := a13 + (a36)
  let a38 : Int := (a18 + (a32)) / 2
  let a39 : Int := a16 + (a37)
  let a40 : Int := a18 + (-a38)
  let a41 : Int := a38 + (-a15)
  let a42 : Int := a14 + (a38)
  let a43 : Int := a35 + (a38)
  let a44 : Int := a40 + (-a27)
  let a45 : Int := a40 + (-a29)
  let a46 : Int := a41 + (-a25)
  let a47 : Int := a8 + (-a44)
  let a48 : Int := a4 + (-a45)
  let a49 : Int := a43 + (-a46)
  let a50 : Int := a42 + (-a47)
  let a51 : Int := a37 + (a47)
  let a52 : Int := a41 + (-a48)
  let a53 : Int := a47 + (a48)
  let a54 : Int := a49 + (-a32)
  let a55 : Int := a39 + (-a49)
  let a56 : Int := a51 + (-a34)
  let a57 : Int := a51 + (-a48)
  let a58 : Int := a12 + (-a53)
  let a59 : Int := a53 + (-a34)
  let a60 : Int := a39 + (a54)
  let a61 : Int := a43 + (a54)
  let a62 : Int := a44 + (a56)
  let a63 : Int := a42 + (a56)
  let a64 : Int := a36 + (a57)
  let a65 : Int := a39 + (-a57)
  let a66 : Int := a51 + (-a59)
  let a67 : Int := a31 + (-a59)
  let a68 : Int := a44 + (a61)
  let a69 : Int := a45 + (-a61)
  let a70 : Int := a45 + (-a66)
  let a71 : Int := a41 + (-a66)
  let b17 : Int := b3 + (-b15)
  let b18 : Int := b7 + (-b9)
  let b19 : Int := b1 + (-b13)
  let b20 : Int := b2 + (-b14)
  let b21 : Int := b7 + (b8)
  let b22 : Int := b9 + (-b12)
  let b23 : Int := b7 + (-b17)
  let b24 : Int := b19 + (-b9)
  let b25 : Int := b20 + (-b10)
  let b26 : Int := b6 + (-b20)
  let b27 : Int := b5 + (-b21)
  let b28 : Int := b6 + (b21)
  let b29 : Int := b11 + (-b22)
  let b30 : Int := b10 + (b22)
  let b31 : Int := (b17 + (b19)) / 2
  let b32 : Int := b28 + (-b30)
  let b33 : Int := b31 + (-b7)
  let b34 : Int := b2 + (b31)
  let b35 : Int := b31 + (-b9)
  let b36 : Int := b31 + (-b17)
  let b37 : Int := b4 + (-b36)
  let b38 : Int := (b32 + (-b18)) / 2
  let b39 : Int := b37 + (-b16)
  let b40 : Int := b18 + (b38)
  let b41 : Int := b38 + (-b12)
  let b42 : Int := b38 + (-b8)
  let b43 : Int := b35 + (b38)
  let b44 : Int := b27 + (b40)
  let b45 : Int := b29 + (-b40)
  let b46 : Int := b41 + (-b25)
  let b47 : Int := b44 + (-b13)
  let b48 : Int := b15 + (b45)
  let b49 : Int := b43 + (-b46)
  let b50 : Int := b42 + (-b47)
  let b51 : Int := b37 + (b47)
  let b52 : Int := b48 + (b41)
  let b53 : Int := b48 + (-b47)
  let b54 : Int := b32 + (-b49)
  let b55 : Int := b39 + (-b49)
  let b56 : Int := b34 + (-b51)
  let b57 : Int := b48 + (b51)
  let b58 : Int := b14 + (b53)
  let b59 : Int := b34 + (b53)
  let b60 : Int := b54 + (-b39)
  let b61 : Int := b43 + (-b54)
  let b62 : Int := b44 + (b56)
  let b63 : Int := b56 + (-b42)
  let b64 : Int := b36 + (-b57)
  let b65 : Int := b57 + (-b39)
  let b66 : Int := b51 + (b59)
  let b67 : Int := b31 + (b59)
  let b68 : Int := b44 + (-b61)
  let b69 : Int := b45 + (-b61)
  let b70 : Int := b66 + (-b45)
  let b71 : Int := b66 + (-b41)
  let z1 : Int := a23 * b62
  let z2 : Int := a50 * b28
  let z3 : Int := a25 * b29
  let z4 : Int := a66 * b35
  let z5 : Int := a30 * b52
  let z6 : Int := a65 * b14
  let z7 : Int := a69 * b69
  let z8 : Int := a12 * b65
  let z9 : Int := a35 * b66
  let z10 : Int := a14 * b8
  let z11 : Int := a58 * b58
  let z12 : Int := a37 * b37
  let z13 : Int := a15 * b12
  let z14 : Int := a71 * b9
  let z15 : Int := a46 * b40
  let z16 : Int := a16 * b16
  let z17 : Int := a56 * b33
  let z18 : Int := a64 * b2
  let z19 : Int := a57 * b34
  let z20 : Int := a67 * b67
  let z21 : Int := a52 * b30
  let z22 : Int := a34 * b57
  let z23 : Int := a29 * b25
  let z24 : Int := a7 * b71
  let z25 : Int := a49 * b48
  let z26 : Int := a2 * b63
  let z27 : Int := a62 * b23
  let z28 : Int := a33 * b56
  let z29 : Int := a24 * b70
  let z30 : Int := a70 * b24
  let z31 : Int := a8 * b60
  let z32 : Int := a59 * b59
  let z33 : Int := a55 * b15
  let z34 : Int := a48 * b49
  let z35 : Int := a54 * b47
  let z36 : Int := a9 * b64
  let z37 : Int := a27 * b26
  let z38 : Int := a40 * b46
  let z39 : Int := a68 * b68
  let z40 : Int := a47 * b54
  let z41 : Int := a13 * b4
  let z42 : Int := a4 * b55
  let z43 : Int := a26 * b27
  let z44 : Int := a38 * b38
  let z45 : Int := a60 * b13
  let z46 : Int := a28 * b50
  let z47 : Int := a63 * b7
  let z48 : Int := a61 * b61
  let z49 : Int := z22 + (-z36)
  let z50 : Int := z44 + (z10)
  let z51 : Int := z13 + (z10)
  let z52 : Int := z32 + (z20)
  let z53 : Int := z12 + (-z41)
  let z54 : Int := z48 + (-z49)
  let z55 : Int := z49 + (-z50)
  let z56 : Int := z38 + (-z52)
  let z57 : Int := z52 + (z53)
  let z58 : Int := z55 + (-z57)
  let z59 : Int := z24 + (-z58)
  let z60 : Int := z9 + (z59)
  let z61 : Int := z57 + (-z60)
  let z62 : Int := z28 + (-z26)
  let z63 : Int := z35 + (-z61)
  let z64 : Int := z46 + (z63)
  let z65 : Int := z17 + (z61)
  let z66 : Int := z4 + (z62)
  let z67 : Int := z55 + (z62)
  let z68 : Int := z27 + (z65)
  let z69 : Int := z47 + (z65)
  let z70 : Int := z30 + (z66)
  let z71 : Int := z66 + (-z14)
  let z72 : Int := z19 + (-z50)
  let z73 : Int := z72 + (-z18)
  let z74 : Int := z60 + (-z51)
  let z75 : Int := z74 + (-z34)
  let z76 : Int := z16 + (z41)
  let z77 : Int := z76 + (z51)
  let z78 : Int := z25 + (-z67)
  let z79 : Int := z40 + (z67)
  let z80 : Int := z69 + (-z73)
  let z81 : Int := z73 + (-z71)
  let z82 : Int := z81 + (-z58)
  let z83 : Int := z37 + (-z56)
  let z84 : Int := z23 + (z56)
  let z85 : Int := z5 + (-z78)
  let z86 : Int := z29 + (z59)
  let z87 : Int := z86 + (z80)
  let z88 : Int := z1 + (-z26)
  let z89 : Int := z88 + (z82)
  let z90 : Int := z15 + (-z53)
  let z91 : Int := z90 + (z80)
  let z92 : Int := z91 + (z82)
  let z93 : Int := z43 + (z92)
  let z94 : Int := z3 + (z92)
  let z95 : Int := z94 + (z51)
  let z96 : Int := z82 + (-z75)
  let z97 : Int := z96 + (-z21)
  let z98 : Int := z2 + (-z80)
  let z99 : Int := z98 + (z79)
  let z100 : Int := z87 + (-z95)
  let z101 : Int := z93 + (-z89)
  let z102 : Int := z93 + (z64)
  let z103 : Int := z87 + (z68)
  let z104 : Int := z83 + (-z68)
  let z105 : Int := z84 + (-z97)
  let z106 : Int := z89 + (-z70)
  let z107 : Int := z70 + (-z84)
  let z108 : Int := z6 + (z18)
  let z109 : Int := z108 + (z97)
  let z110 : Int := z109 + (z99)
  let z111 : Int := z99 + (-z83)
  let z112 : Int := z8 + (-z36)
  let z113 : Int := z112 + (-z51)
  let z114 : Int := z113 + (z64)
  let z115 : Int := z114 + (-z85)
  let z116 : Int := z11 + (-z20)
  let z117 : Int := z116 + (-z64)
  let z118 : Int := z117 + (-z97)
  let z119 : Int := z118 + (z99)
  let z120 : Int := z119 + (-z85)
  let z121 : Int := z95 + (z85)
  let z122 : Int := z33 + (z69)
  let z123 : Int := z122 + (z78)
  let z124 : Int := z123 + (z100)
  let z125 : Int := z71 + (z63)
  let z126 : Int := z125 + (z45)
  let z127 : Int := z126 + (z101)
  let z128 : Int := z31 + (z58)
  let z129 : Int := z128 + (-z79)
  let z130 : Int := z129 + (z104)
  let z131 : Int := z39 + (z101)
  let z132 : Int := z131 + (z104)
  let z133 : Int := z132 + (z54)
  let z134 : Int := z7 + (-z100)
  let z135 : Int := z134 + (-z54)
  let z136 : Int := z135 + (z107)
  let z137 : Int := z75 + (-z107)
  let z138 : Int := z137 + (-z42)
  ([z106, z105, z136, z138, z133, z111, z103, z130, z102, z120, z121, z115, z127, z110, z124, z77], (a17 + (a19)) % 2 == 0 && (a18 + (a32)) % 2 == 0 && (b17 + (b19)) % 2 == 0 && (b32 + (-b18)) % 2 == 0)
theorem q444_exact : ∀ i j : Nat, i < 16 → j < 16 →
    q444 i j = (target 4 4 4 false 4 i j, true) := by
  apply certified
  decide +kernel
#print axioms q444_exact

def sym30 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let a11 : Int := -a10 + (-a10)
  let a12 : Int := -a9 + (-a9)
  let a13 : Int := a8 + (a8)
  let a14 : Int := a7 + (a7)
  let a15 : Int := a5 + (a5)
  let a16 : Int := -a4 + (-a4)
  let a17 : Int := a3 + (a3)
  let a18 : Int := a1 + (a1)
  let a19 : Int := a2 + (a2)
  let a20 : Int := a6 + (a6)
  let a21 : Int := a6 + (a12)
  let a22 : Int := a18 + (a17)
  let a23 : Int := a20 + (a15)
  let a24 : Int := a17 + (a13)
  let a25 : Int := a20 + (a13)
  let a26 : Int := a14 + (a19)
  let a27 : Int := -a16 + (a18)
  let a28 : Int := a18 + (a19)
  let a29 : Int := a20 + (a19)
  let a30 : Int := a11 + (a11)
  let a31 : Int := a17 + (a17)
  let a32 : Int := a2 + (a22)
  let a33 : Int := -a16 + (a22)
  let a34 : Int := a17 + (-a12)
  let a35 : Int := a12 + (a12)
  let a36 : Int := -a12 + (a24)
  let a37 : Int := a21 + (a24)
  let a38 : Int := -a14 + (a23)
  let a39 : Int := -a16 + (-a16)
  let a40 : Int := a32 + (a16)
  let a41 : Int := a14 + (a14)
  let a42 : Int := a19 + (a33)
  let a43 : Int := a2 + (a40)
  let a44 : Int := a6 + (a37)
  let a45 : Int := -a14 + (a29)
  let a46 : Int := a29 + (a29)
  let a47 : Int := a19 + (a31)
  let a48 : Int := a34 + (a25)
  let a49 : Int := a25 + (a25)
  let a50 : Int := a23 + (a26)
  let a51 : Int := a26 + (a26)
  let a52 : Int := a31 + (-a35)
  let a53 : Int := a41 + (-a35)
  let a54 : Int := a20 + (a31)
  let a55 : Int := a39 + (a30)
  let a56 : Int := a18 + (a30)
  let a57 : Int := a28 + (a47)
  let a58 : Int := a19 + (a38)
  let a59 : Int := a38 + (a38)
  let a60 : Int := a35 + (a49)
  let a61 : Int := a31 + (a49)
  let a62 : Int := a55 + (a53)
  let a63 : Int := a41 + (a46)
  let a64 : Int := a15 + (a46)
  let a65 : Int := a16 + (a57)
  let a66 : Int := a56 + (a57)
  let a67 : Int := a45 + (a64)
  let a68 : Int := a15 + (a64)
  let a69 : Int := a53 + (a66)
  let a70 : Int := a61 + (a66)
  let a71 : Int := a41 + (a70)
  let a72 : Int := a68 + (a70)
  let b11 : Int := -b9 + (b7)
  let b12 : Int := b9 + (b6)
  let b13 : Int := -b8 + (b6)
  let b14 : Int := b7 + (b6)
  let b15 : Int := -b6 + (b5)
  let b16 : Int := -b10 + (b4)
  let b17 : Int := -b9 + (b4)
  let b18 : Int := -b8 + (b3)
  let b19 : Int := b7 + (b2)
  let b20 : Int := -b3 + (b2)
  let b21 : Int := -b6 + (b2)
  let b22 : Int := -b7 + (b2)
  let b23 : Int := -b10 + (b1)
  let b24 : Int := -b3 + (b1)
  let b25 : Int := -b4 + (b1)
  let b26 : Int := b3 + (b17)
  let b27 : Int := b7 + (b5)
  let b28 : Int := b5 + (b5)
  let b29 : Int := -b7 + (b13)
  let b30 : Int := b13 + (b11)
  let b31 : Int := -b8 + (-b21)
  let b32 : Int := b24 + (b17)
  let b33 : Int := b21 + (b17)
  let b34 : Int := b20 + (b11)
  let b35 : Int := b20 + (-b11)
  let b36 : Int := -b8 + (b26)
  let b37 : Int := -b10 + (b26)
  let b38 : Int := b1 + (-b26)
  let b39 : Int := b9 + (b29)
  let b40 : Int := b21 + (-b18)
  let b41 : Int := b3 + (b18)
  let b42 : Int := b16 + (b22)
  let b43 : Int := b2 + (b22)
  let b44 : Int := b1 + (-b33)
  let b45 : Int := b11 + (b15)
  let b46 : Int := b15 + (b15)
  let b47 : Int := -b6 + (b43)
  let b48 : Int := b28 + (-b43)
  let b49 : Int := b25 + (b38)
  let b50 : Int := b29 + (b41)
  let b51 : Int := b12 + (-b41)
  let b52 : Int := b31 + (b44)
  let b53 : Int := -b3 + (b44)
  let b54 : Int := b35 + (b35)
  let b55 : Int := b50 + (b39)
  let b56 : Int := -b2 + (b49)
  let b57 : Int := b54 + (b49)
  let b58 : Int := b47 + (b46)
  let b59 : Int := b48 + (b46)
  let b60 : Int := b56 + (b59)
  let b61 : Int := b51 + (-b59)
  let z1 : Int := a44 * b55
  let z2 : Int := a50 * b27
  let z3 : Int := a67 * b15
  let z4 : Int := a62 * b16
  let z5 : Int := a41 * b42
  let z6 : Int := a27 * b32
  let z7 : Int := a58 * b58
  let z8 : Int := a40 * b35
  let z9 : Int := a60 * b18
  let z10 : Int := a2 * b60
  let z11 : Int := a48 * b14
  let z12 : Int := a65 * b38
  let z13 : Int := a71 * b11
  let z14 : Int := a54 * b40
  let z15 : Int := -a35 * b37
  let z16 : Int := a37 * b39
  let z17 : Int := a59 * b21
  let z18 : Int := a31 * b52
  let z19 : Int := a63 * b45
  let z20 : Int := a36 * b30
  let z21 : Int := a51 * b33
  let z22 : Int := a69 * b17
  let z23 : Int := a39 * b23
  let z24 : Int := a43 * b57
  let z25 : Int := a33 * b34
  let z26 : Int := a6 * b61
  let z27 : Int := a72 * b7
  let z28 : Int := a42 * b19
  let z29 : Int := a47 * b53
  let z30 : Int := a52 * b36
  let z31 : Int := z10 + (-z26)
  let z32 : Int := z3 + (-z31)
  let z33 : Int := z18 + (-z29)
  let z34 : Int := z8 + (z12)
  let z35 : Int := z14 + (z33)
  let z36 : Int := z32 + (-z35)
  let z37 : Int := z1 + (-z16)
  let z38 : Int := z24 + (-z34)
  let z39 : Int := z9 + (-z37)
  let z40 : Int := z7 + (-z17)
  let z41 : Int := z25 + (-z28)
  let z42 : Int := z11 + (-z20)
  let z43 : Int := z2 + (-z19)
  let z44 : Int := z16 + (z39)
  let z45 : Int := z36 + (-z43)
  let z46 : Int := z3 + (-z40)
  let z47 : Int := z29 + (z38)
  let z48 : Int := z43 + (z46)
  let z49 : Int := z30 + (z42)
  let z50 : Int := z6 + (-z41)
  let z51 : Int := z8 + (-z38)
  let z52 : Int := z50 + (z51)
  let z53 : Int := z27 + (-z44)
  let z54 : Int := z36 + (z45)
  let z55 : Int := z48 + (-z53)
  let z56 : Int := z13 + (z55)
  let z57 : Int := z34 + (-z47)
  let z58 : Int := z22 + (-z49)
  let z59 : Int := z21 + (z52)
  let z60 : Int := z14 + (z37)
  let z61 : Int := z56 + (z59)
  let z62 : Int := z33 + (z57)
  let z63 : Int := z14 + (-z39)
  let z64 : Int := z12 + (-z47)
  let z65 : Int := z58 + (-z61)
  let z66 : Int := z31 + (-z54)
  let z67 : Int := z50 + (-z51)
  let z68 : Int := z10 + (-z64)
  let z69 : Int := z68 + (z28)
  let z70 : Int := -z62 + (-z41)
  let z71 : Int := z52 + (-z23)
  let z72 : Int := -z32 + (z7)
  let z73 : Int := z72 + (z66)
  let z74 : Int := z73 + (z21)
  let z75 : Int := z2 + (-z46)
  let z76 : Int := -z36 + (z40)
  let z77 : Int := z76 + (z66)
  let z78 : Int := z77 + (z35)
  let z79 : Int := z48 + (-z5)
  let z80 : Int := z79 + (z21)
  let z81 : Int := z60 + (z14)
  let z82 : Int := z81 + (-z16)
  let z83 : Int := z82 + (z18)
  let z84 : Int := z83 + (z49)
  let z85 : Int := z11 + (z63)
  let z86 : Int := z85 + (-z26)
  let z87 : Int := z42 + (-z44)
  let z88 : Int := -z15 + (z44)
  let z89 : Int := z88 + (z49)
  let z90 : Int := z2 + (z32)
  let z91 : Int := z90 + (-z40)
  let z92 : Int := z91 + (z11)
  let z93 : Int := z92 + (z64)
  let z94 : Int := z93 + (-z63)
  let z95 : Int := z94 + (-z27)
  let z96 : Int := z95 + (z28)
  let z97 : Int := z42 + (z56)
  let z98 : Int := z97 + (z62)
  let z99 : Int := z98 + (-z41)
  let z100 : Int := z4 + (-z5)
  let z101 : Int := z100 + (-z15)
  let z102 : Int := z101 + (-z65)
  let z103 : Int := z102 + (-z23)
  ([z67, z69, z70, z71, z74, z75, z78, z80, z84, z86, z87, z89, -z65, z96, z99, z103], true)
theorem sym30_exact : ∀ i j : Nat, i < 10 → j < 10 →
    sym30 i j = (target 4 4 4 true 4 i j, true) := by
  apply certified
  decide +kernel
#print axioms sym30_exact

def sym32 (i j : Nat) : List Int × Bool :=
  let a1 : Int := if i == 0 then 1 else 0
  let a2 : Int := if i == 1 then 1 else 0
  let a3 : Int := if i == 2 then 1 else 0
  let a4 : Int := if i == 3 then 1 else 0
  let a5 : Int := if i == 4 then 1 else 0
  let a6 : Int := if i == 5 then 1 else 0
  let a7 : Int := if i == 6 then 1 else 0
  let a8 : Int := if i == 7 then 1 else 0
  let a9 : Int := if i == 8 then 1 else 0
  let a10 : Int := if i == 9 then 1 else 0
  let b1 : Int := if j == 0 then 1 else 0
  let b2 : Int := if j == 1 then 1 else 0
  let b3 : Int := if j == 2 then 1 else 0
  let b4 : Int := if j == 3 then 1 else 0
  let b5 : Int := if j == 4 then 1 else 0
  let b6 : Int := if j == 5 then 1 else 0
  let b7 : Int := if j == 6 then 1 else 0
  let b8 : Int := if j == 7 then 1 else 0
  let b9 : Int := if j == 8 then 1 else 0
  let b10 : Int := if j == 9 then 1 else 0
  let a11 : Int := a7 + (a9)
  let a12 : Int := a10 + (a11)
  let a13 : Int := a2 + (a6)
  let a14 : Int := a1 + (a3)
  let a15 : Int := a4 + (a9)
  let a16 : Int := a3 + (a8)
  let a17 : Int := a13 + (a15)
  let a18 : Int := a12 + (-a14)
  let a19 : Int := a2 + (-a5)
  let a20 : Int := a3 + (-a6)
  let a21 : Int := a5 + (a7)
  let a22 : Int := a4 + (-a10)
  let a23 : Int := a16 + (a15)
  let a24 : Int := a22 + (-a7)
  let a25 : Int := a9 + (a10)
  let a26 : Int := -a21 + (-a6)
  let a27 : Int := a26 + (-a18)
  let a28 : Int := a19 + (a20)
  let a29 : Int := a28 + (-a11)
  let a30 : Int := -a13 + (-a18)
  let a31 : Int := a30 + (-a12)
  let a32 : Int := a5 + (a6)
  let a33 : Int := a13 + (a16)
  let a34 : Int := a14 + (-a17)
  let a35 : Int := a20 + (a4)
  let a36 : Int := a35 + (-a12)
  let a37 : Int := a14 + (a17)
  let a38 : Int := a37 + (a16)
  let a39 : Int := a6 + (a7)
  let a40 : Int := a19 + (-a7)
  let a41 : Int := a4 + (a11)
  let a42 : Int := a20 + (-a9)
  let a43 : Int := a13 + (a21)
  let a44 : Int := a1 + (-a2)
  let a45 : Int := a44 + (-a4)
  let a46 : Int := a4 + (a12)
  let b11 : Int := b9 + (-b10)
  let b12 : Int := b2 + (-b6)
  let b13 : Int := b7 + (b11)
  let b14 : Int := b5 + (b12)
  let b15 : Int := b3 + (-b4)
  let b16 : Int := b1 + (-b3)
  let b17 : Int := b8 + (-b9)
  let b18 : Int := b7 + (-b14)
  let b19 : Int := b2 + (-b11)
  let b20 : Int := b4 + (-b9)
  let b21 : Int := b12 + (b17)
  let b22 : Int := b4 + (-b11)
  let b23 : Int := b7 + (-b15)
  let b24 : Int := b2 + (-b4)
  let b25 : Int := b5 + (-b6)
  let b26 : Int := b6 + (-b17)
  let b27 : Int := b16 + (b11)
  let b28 : Int := b3 + (-b9)
  let b29 : Int := b2 + (-b13)
  let b30 : Int := b19 + (-b9)
  let b31 : Int := b21 + (-b3)
  let b32 : Int := b31 + (b7)
  let b33 : Int := b14 + (-b6)
  let b34 : Int := b26 + (-b23)
  let b35 : Int := b3 + (-b6)
  let b36 : Int := b16 + (-b25)
  let b37 : Int := b19 + (-b13)
  let b38 : Int := b14 + (-b13)
  let b39 : Int := b16 + (b2)
  let b40 : Int := b39 + (-b3)
  let b41 : Int := -b20 + (-b18)
  let b42 : Int := b3 + (-b26)
  let b43 : Int := b25 + (-b18)
  let b44 : Int := b22 + (-b13)
  let b45 : Int := b15 + (-b18)
  let b46 : Int := b12 + (-b4)
  let b47 : Int := b46 + (b13)
  let b48 : Int := b21 + (-b15)
  let b49 : Int := b3 + (-b23)
  let b50 : Int := b3 + (-b13)
  let z1 : Int := a4 * b27
  let z2 : Int := a23 * b28
  let z3 : Int := a24 * b29
  let z4 : Int := a25 * b30
  let z5 : Int := a27 * b2
  let z6 : Int := a9 * b32
  let z7 : Int := a29 * b12
  let z8 : Int := a31 * b24
  let z9 : Int := a32 * b33
  let z10 : Int := a6 * b34
  let z11 : Int := a33 * b35
  let z12 : Int := a34 * b15
  let z13 : Int := a2 * b36
  let z14 : Int := a22 * b37
  let z15 : Int := a7 * b38
  let z16 : Int := a36 * b20
  let z17 : Int := a38 * b3
  let z18 : Int := a14 * b40
  let z19 : Int := a39 * b41
  let z20 : Int := a16 * b42
  let z21 : Int := a19 * b43
  let z22 : Int := a40 * -b18
  let z23 : Int := a41 * b44
  let z24 : Int := a13 * b45
  let z25 : Int := a11 * b47
  let z26 : Int := a12 * b24
  let z27 : Int := a42 * b48
  let z28 : Int := a43 * b14
  let z29 : Int := a17 * b49
  let z30 : Int := a45 * b16
  let z31 : Int := a15 * b50
  let z32 : Int := a46 * b22
  let z33 : Int := -z16 + (z32)
  let z34 : Int := z31 + (-z29)
  let z35 : Int := -z31 + (z28)
  let z36 : Int := z32 + (z26)
  let z37 : Int := z18 + (-z26)
  let z38 : Int := -z7 + (-z25)
  let z39 : Int := -z29 + (z24)
  let z40 : Int := -z25 + (-z23)
  let z41 : Int := -z31 + (z23)
  let z42 : Int := -z21 + (z22)
  let z43 : Int := -z24 + (z22)
  let z44 : Int := z34 + (z17)
  let z45 : Int := z37 + (z17)
  let z46 : Int := -z11 + (z17)
  let z47 : Int := z35 + (-z15)
  let z48 : Int := z44 + (-z12)
  let z49 : Int := -z26 + (z12)
  let z50 : Int := z27 + (z12)
  let z51 : Int := z50 + (-z10)
  let z52 : Int := -z15 + (-z10)
  let z53 : Int := z52 + (-z9)
  let z54 : Int := z38 + (-z9)
  let z55 : Int := z28 + (-z9)
  let z56 : Int := z49 + (-z8)
  let z57 : Int := z33 + (-z8)
  let z58 : Int := z51 + (z6)
  let z59 : Int := z31 + (z6)
  let z60 : Int := z30 + (z5)
  let z61 : Int := -z15 + (z5)
  let z62 : Int := z57 + (-z4)
  let z63 : Int := z59 + (-z4)
  let z64 : Int := z15 + (z3)
  let z65 : Int := -z14 + (z3)
  let z66 : Int := z20 + (-z2)
  let z67 : Int := z48 + (-z2)
  let z68 : Int := z60 + (z1)
  let z69 : Int := z31 + (z1)
  let z70 : Int := -z24 + (z41)
  let z71 : Int := z55 + (z42)
  let z72 : Int := -z15 + (-z42)
  let z73 : Int := z62 + (z61)
  let z74 : Int := z28 + (z61)
  let z75 : Int := z47 + (-z39)
  let z76 : Int := -z4 + (z65)
  let z77 : Int := z32 + (-z65)
  let z78 : Int := z39 + (z46)
  let z79 : Int := z66 + (z46)
  let z80 : Int := z76 + (z36)
  let z81 : Int := z40 + (z36)
  let z82 : Int := z78 + (-z56)
  let z83 : Int := z70 + (z72)
  let z84 : Int := z13 + (z72)
  let z85 : Int := z68 + (z77)
  let z86 : Int := -z23 + (z77)
  let z87 : Int := z58 + (z54)
  let z88 : Int := z74 + (z54)
  let z89 : Int := z64 + (z81)
  let z90 : Int := z63 + (z81)
  let z91 : Int := z69 + (z86)
  let z92 : Int := z88 + (z86)
  let z93 : Int := z84 + (z75)
  let z94 : Int := z19 + (z75)
  let z95 : Int := z73 + (z94)
  let z96 : Int := z41 + (z94)
  let z97 : Int := z26 + (z92)
  let z98 : Int := z82 + (-z92)
  let z99 : Int := z53 + (z96)
  let z100 : Int := z43 + (z96)
  let z101 : Int := z41 + (z93)
  let z102 : Int := z85 + (z93)
  let z103 : Int := z56 + (z102)
  let z104 : Int := z45 + (-z102)
  let z105 : Int := z83 + (z95)
  let z106 : Int := z87 + (z95)
  let z107 : Int := z79 + (-z106)
  let z108 : Int := z67 + (-z105)
  ([z103, z97, z106, z105, z101, z71, z99, z100, z104, z98, z107, z108, z91, z89, z90, z80], true)
theorem sym32_exact : ∀ i j : Nat, i < 10 → j < 10 →
    sym32 i j = (target 4 4 4 true 1 i j, true) := by
  apply certified
  decide +kernel
#print axioms sym32_exact

end Circuits
