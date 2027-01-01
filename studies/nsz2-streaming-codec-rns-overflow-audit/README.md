# NSZ2 Streaming Codec and Quaternion RNS Overflow Audit

This study supplies a pure-Init Lean 4.37.1 formalization (81 public theorems), an O(1)-RAM trailer-indexed streaming codec (`NSZ2`) with Merkle single-range verification, and an offline standard-library exact verifier for two kernel problems.

Part 1 proves the exact arithmetic behind the 9-channel Tier-A quaternion RNS modulus product, the `int32` to `int64` quaternion dot-product overflow threshold and repairs, the CUDA `e8_warp_fused` half-warp shuffle divergence condition, and the universal ring isomorphism across all 53 odd primes up to 251.

Part 2 closes two gaps in header-manifest streaming containers (`NSZ1`) by writing frames in O(1) RAM with an end-of-file trailer manifest and domain-separated Merkle inclusion proofs for single-range reads.

## Files

| File | Role |
| --- | --- |
| `Nsz2StreamingRnsOverflowCore.lean` | Pure-Init Lean 4.37.1 formalization (81 public theorems, zero Mathlib, zero `sorry`, zero `native_decide`) |
| `check_axioms.lean` | `#print axioms` audit covering every public theorem |
| `stream_ns_cert_codec.py` | Pure-stdlib O(1)-RAM `NSZ2` trailer-indexed streaming codec, Merkle range decoder, and Buckmaster `alpha1.tar` exact integer oracles |
| `verify_nsz2_rns_overflow.py` | Offline exact verifier covering all RNS, overflow, warp-mask, 53-prime, and `NSZ2` invariants (zero floats, zero bare asserts) |
| `lean-toolchain` | Pinned Lean toolchain (`leanprover/lean4:v4.37.1`) |
| `SHA256SUMS.txt` | SHA-256 digests for all study files |

## Summary of proved results

### Part 1: Quaternion RNS and overflow audit

- **9-channel Tier-A product and Garner interval:** The product of `(157, 169, 173, 181, 193, 197, 229, 233, 241)` is `P9 = 406,202,896,723,814,128,133` (`2^68 < P9 < 2^69`), not `541,341,252,713,864,458,509` (an overestimate of `135,138,355,990,050,330,376`). The interval `[-120 * P8, 121 * P8 - 1]` has width `P9` and covers signed `int64`.

- **Quaternion dot-product overflow and repairs:** Every length-`N` quaternion dot product with entries bounded by `MA` and `MB` satisfies `|c_k| <= 4 * N * MA * MB`. At `N = 1` and `h = 2^31 - 1`, `(h, h, h, h) * (h, -h, -h, -h)` gives real part `18,446,744,056,529,682,436 > 2^63 - 1`.

- **Sharp safe caps and repairs:** Symmetric `int64` caps are `1,518,500,249` (`N = 1`), `189,812,531` (`N = 64`), `94,906,265` (`N = 256`), and `47,453,132` (`N = 1024`). Signed `int128` accumulation fits full `int32` inputs for every `N <= 2^63`, and a 1-bit right shift fits `N = 1` in `int64`.

- **Warp-lane mask conservation:** In a 32-lane warp split into paired half-warps `(2w, 2w + 1)` with even stride `2W`, both half-warps run equal loop iterations for every `w < W` if and only if `B` is even. Odd `B` (such as `B = 1`, `total_hw = 8`) breaks a `0xFFFFFFFF` shuffle mask; disjoint 16-lane masks `0x0000FFFF` and `0xFFFF0000` match width-16 reductions for all `B`.

- **All 53 odd primes up to 251:** The map `phi` from Lipschitz quaternions mod `p` to two-by-two matrices over `Z/pZ` is proved symbolically to be a ring isomorphism with inverse `phiInv` for every odd `p` carrying a witness `x^2 + y^2 + 1 == 0 (mod p)`.

- **Channel capacity and tile guards:** All 53 odd primes up to 251 (`24` split `1 mod 4`, `29` inert `3 mod 4`, 334-bit product) yield `2/1` multiply collapse vs Gaussian 180-bit `50/29` (`58` channels vs `100` naive), with `K_BLOCK_MAX = 131056` (`K_quat_max = 65528`).

### Part 2: NSZ2 streaming codec and Merkle range verification

- **O(1)-RAM trailer framing:** `NSZ2` writes an 8-byte header, streams compressed frames directly to disk (`peak_live_frames = 1` vs `F` buffered frames in `NSZ1`), and appends the canonical manifest, per-frame offsets, and an 8-byte footer (`container_size = comp_bytes + manifest_len + 16`).

- **Single-range Merkle decode:** Any byte span `[off, off + len)` touches at most `ceil(len / S) + 1` uniform frames of size `S`. On the deterministic 399,360-byte synthetic tar (`S = 32768`, 13 frames), every member decodes in at most 5 of 13 frames, each verified against the trailer Merkle root using RFC-6962 domain-separated proofs (`leaf_tag = 0`, `node_tag = 1`, depth 4).

- **Fail-closed negative traps:** Six traps are proved and tested offline: compressed frame bit-flip in full verify and range decode, trailing bytes after footer, external SHA-256 mismatch (including empty digest vs `hold_splines.npz`), same-path output alias refusal, and tampered trailer Merkle root.

- **Exact Buckmaster domain oracles:** Integer checks cover the 7-part `alpha1.tar` range layout (`1,362,896,250,880` bytes), the fail-closed Mechanism-A boundary (`level = 15, i = 132, j = 0` on `|y| = 165` classified `straddle`), the `75,799`-port census (`98.97%` interior vs `0.75%` strict exterior, heavy-child stack peak 125), and the post-order peak theorem `P(T)`.

## Scope limits

No GPU kernel, CUDA binary, or remote Hugging Face download is executed in this study. All codec tests run offline on deterministic synthetic multi-class tar data with zero binary weight assets.

## Reproduction

```bash
# Python R4 3-mode verification (byte-identical stdout, zero stderr)
python3 -I -B stream_ns_cert_codec.py
python3 -I -B verify_nsz2_rns_overflow.py
python3 -I -O -B verify_nsz2_rns_overflow.py
python3 -I -B -W error verify_nsz2_rns_overflow.py

# Lean 4.37.1 verification (pure Init, zero Mathlib)
lean -DwarningAsError=true -M 2048 -j 1 -o /tmp/Nsz2StreamingRnsOverflowCore.olean Nsz2StreamingRnsOverflowCore.lean
LEAN_PATH=/tmp leanchecker --fresh Nsz2StreamingRnsOverflowCore
LEAN_PATH=/tmp lean -DwarningAsError=true -M 2048 -j 1 check_axioms.lean

# File seal check
sha256sum -c SHA256SUMS.txt
```
