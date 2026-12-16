# Lagged-Epoch Ring-Buffer Doorbell & 0-ULP Exact-Interval Gumbel-Max Guard

Asynchronous producer/consumer ring buffers corrupt live reads the instant capacity drops to `lag_max + 1`, and floating-point Gumbel-Max decoding flips its winning token across fused and unfused kernels whenever the true margin sits inside rounding noise. Both failure modes share a structural cause: an uncertified boundary where modular wrap or rounding slack lets two distinct states collide. This self-contained study isolates exact, necessary-and-sufficient kernel guards for both invariants and verifies them independently across Lean 4.36.0 (pure `Init`), exact Python stdlib (`int` / `fractions.Fraction`), and strict C11 (`__int128`).

## Exact Invariants & Verified Results

### 1. Lagged-Epoch Zero-Draft Ring-Buffer Doorbell (`R >= lag_max + 2`)

A producer writes monotonically increasing epochs `e = 0, 1, 2, ...` into slot `e % R` of a ring buffer of capacity `R >= 2`, while a consumer lags by at most `lag_max` epochs (`0 <= head - c <= lag_max`) and may read any epoch `k` in `[c, head]` as the producer prepares `head + 1`.

- **Exact capacity boundary (`iff`):** `R >= lag_max + 2` holds if and only if `(head + 1) % R != k % R` for every valid state `(head, c)` with `c <= head`, `head - c <= lag_max`, and every active consumer epoch `c <= k <= head`. Under `R >= lag_max + 2`, all epochs across the extended window `[c, head + 1]` occupy pairwise distinct slots, and `i -> (c + i) % R` forms a bijection on `[0, R)`.
- **Sharpness at `R = lag_max + 1`:** For every base epoch `c` and lag ceiling `lag_max`, setting `R = lag_max + 1` and `head = c + lag_max` satisfies all lag bounds yet forces `(head + 1) % R = c % R`, colliding immediately with the oldest active consumer slot.
- **Deterministic multi-config traces:** Across 6 valid `(R, lag_max)` configurations (`lag_max in {0, 1, 2, 4, 8, 16}`, `R = lag_max + 2`, including high base epochs near `2^64 - 1` for wrap-free 64-bit monotonic visibility), 6,144 trace steps execute 20,070 active-slot checks and 96 window-bijection checks with **0 collisions**. All 6 boundary configurations at `R = lag_max + 1` reproduce deterministic collision witnesses at `head - c = lag_max`, and brute-force enumeration confirms `108/108` `(R, lag_max)` pairs (`lag_max <= 8`, `R <= 12`, `c <= 16`).

### 2. Exact-Interval 0-ULP Gumbel-Max / Argmax Stability Guard

Candidate scores `logit_i + gumbel_i` are enclosed in signed exact rational intervals `[L_i, U_i]` (`num / den`, `den > 0`), combined by exact interval addition and compared without floating-point rounding via cleared-denominator integer inequalities `U_j.num * L_w.den < L_w.num * U_j.den`.

- **0-ULP winner invariance:** Whenever a candidate `w` satisfies `U_j < L_w` for every rival `j != w`, every rounding realization `r_i in [L_i, U_i]` selects the unique maximizer `w`, so any two implementations (fused CUDA kernel, CPU reference, BF16/FP32 re-association) whose rounded values stay inside `[L_i, U_i]` agree with zero winner flips. When `min_{j != w} (L_w - U_j) > 2 * eps`, symmetric additive perturbations bounded by `eps` preserve the same strict ordering.
- **Sharpness & isolated IEEE-754 rounding-cliff control:** Whenever two brackets strictly overlap (`L_j < U_w` and `L_w < U_j`), valid realizations inside those exact brackets exist for both winners. In an isolated `binary32` and `binary64` negative control (volatile float evaluation kept strictly outside exact arithmetic), two dyadic 3-term sums separated by `0.5 ULP` (`1 + 1.0 ULP` vs `1 + 0.5 ULP`) flip their winner between left-to-right `(a + b) + c` (picks candidate 1) and right-to-left `a + (b + c)` (picks candidate 0); the exact interval guard rejects both near-ties and certifies all 4-ULP shifted margins, where both orderings pick candidate 0.
- **Executable oracle & tamper resistance:** Across 24 signed heterogeneous-denominator cases (`K in {4, 8, 16, 32}`), all 16 separated cases pass 4 adversarial realizations and `2 * eps` perturbation margins (`16/16`), while all 8 overlapping near-ties are rejected with explicit overlap witnesses. Both Python and C11 independently kill **72/72** forged certificates across **8** tamper classes (`0` false accepts).

## 4-Language Independent Verification Summary

| Layer | File | Verification Scope | Key Outcome |
| :--- | :--- | :--- | :--- |
| Lean 4.36.0 (`Init` only) | [`lean/RingDoorbellGumbelGuard.lean`](lean/RingDoorbellGumbelGuard.lean) | Native `Nat.mod` (`%`) doorbell `iff`, bijection, sharpness, and signed `ExactRat` 0-ULP argmax invariance | 74/74 universally quantified theorems, `[]` axioms on all 74, `leanchecker --fresh` RC=0 (1.11s, 142.55 MiB peak RSS) |
| Exact Python (stdlib) | [`verify.py`](verify.py) | `int` + `fractions.Fraction` oracle, canonical `certificate.json` SHA-256, 72 mutants, isolated float cliff | Byte-identical across `-I -B`, `-I -O -B`, `-I -B -W error`; 0 bare `assert`s |
| Strict C11 (`__int128`) | [`verify.c`](verify.c) | Independent JSON + FIPS 180-4 SHA-256, trace replay, overflow-checked `__int128` rationals, volatile float cliff, 72 mutants | Clean under `-O3 -pedantic` and ASan+UBSan; byte-identical to Python; ~148M checks/s (`-O3`) |
| End-to-End Driver | [`check.sh`](check.sh) | Runs Lean build + `leanchecker --fresh`, Python 3-mode parity, C11 O3 + sanitizers, diff checks, benchmark | Single-command reproducible pass |

## Reproducing Locally

```bash
# Run the complete Lean + Python 3-mode + C11 (O3 & ASan/UBSan) verification suite:
CUDA_VISIBLE_DEVICES="" ./ring_doorbell_gumbel_guard/check.sh
```

`check.sh` fails closed when `leanchecker` is absent, because the standalone `--fresh` kernel replay is part of the evidence. Set `ALLOW_MISSING_LEANCHECKER=1` to skip that replay explicitly (the run then no longer establishes it). The same suite runs in CI via [`.github/workflows/verify-ring-doorbell-gumbel-guard.yml`](../../.github/workflows/verify-ring-doorbell-gumbel-guard.yml).

Individual steps can also be executed directly:

```bash
# 1. Pure-Init Lean 4 build and standalone kernel replay
(cd ring_doorbell_gumbel_guard/lean && lake build && \
  LEAN_PATH=".lake/build/lib/lean:$(lean --print-libdir)" leanchecker --fresh RingDoorbellGumbelGuard)

# 2. 3-mode deterministic Python check
for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
    python3 $flags ring_doorbell_gumbel_guard/verify.py --cert ring_doorbell_gumbel_guard/certificate.json
done

# 3. Independent C11 strict verifier (-O3 and ASan/UBSan)
gcc -std=c11 -O3 -Wall -Wextra -Werror -pedantic ring_doorbell_gumbel_guard/verify.c -o /tmp/rdgg_o3
/tmp/rdgg_o3 ring_doorbell_gumbel_guard/certificate.json
/tmp/rdgg_o3 ring_doorbell_gumbel_guard/certificate.json --bench 200
rm -f /tmp/rdgg_o3
```

## Scope & Limitations

- The ring-buffer proof establishes slot non-aliasing and monotonic epoch progress; hardware acquire/release memory fences and cache-coherency ordering between host and device remain orthogonal platform obligations.
- The 0-ULP argmax guard certifies uniqueness when `[L_i, U_i]` bounds hold and `L_w > U_j` for all `j != w`; when an uncertified near-tie occurs, the guard rejects certification rather than guessing a tie-break, leaving fallback policy (higher-precision recomputation or deterministic deferral) to the caller.
- The C11 verifier uses `__int128` with explicit pre-operation overflow guards (`__extension__` under `-std=c11 -pedantic`), so denominators whose products exceed 127 signed bits fail closed rather than wrapping.
