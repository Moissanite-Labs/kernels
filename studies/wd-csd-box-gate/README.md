# WD-CSD box gate

A single byte per shared tile, split or KV head can certify that every head in the group will take the ball in `min(ball, box)`. The test compares two small integers before loading the box. A miss evaluates the original hybrid. It never drops a cluster itself.

The best first target is the [Metal screen in #57](https://github.com/Moissanite-Labs/kernels/blob/330d834c3586949847fd1eec7b0af3d9f077280a/studies/m1max-wdcsd-v5-1-metal/src/wdcsd_v5_1_metal.mm#L351-L427). It already computes both query norms and loads a separate 128-byte width vector plus a two-byte scale. The [Triton screen in #56](https://github.com/Moissanite-Labs/kernels/blob/bdca1932f0177c517a40e393c1b6db8d16cf4da0/studies/wd-csd-v6/wd_csd_v6_triton.py#L119-L171) still needs both endpoints to reconstruct the midpoint. It can skip width arithmetic only and would need an extra query L1 reduction.

## CPU results

The replay reconstructs the synthetic INT8-K controls in [#57 at 330d834](https://github.com/Moissanite-Labs/kernels/blob/330d834c3586949847fd1eec7b0af3d9f077280a/studies/m1max-wdcsd-v5-1-metal/src/wdcsd_v5_1_metal.mm#L2482-L2504). Each tile shares 16 clusters across 4 heads. A skip requires all 64 comparisons to pass.

| #57 input and seed | Certified tiles | Certified splits | Certified KV groups | Mode B active, ball / hybrid / adaptive |
|---|---:|---:|---:|---:|
| Isotropic 128K, `0x54000004` | 2,048/2,048 | 256/256 | 8/8 | 5,142 / 5,142 / 5,142 |
| Anisotropic 65× 128K, `0xA1500004` | 0/2,048 | 0/256 | 0/8 | 131,072 / 26,026 / 26,026 |
| Isotropic 512K, `0x54000006` | 8,192/8,192 | 512/512 | 8/8 | 3,530 / 3,530 / 3,530 |

The first choice for `t` below was the rounded mean width code. It certified 2,047 of 2,048 isotropic tiles at 128K. After inspecting that miss, we tried the rounded root mean square (RMS) used in the table. Both choices passed all 8,192 tiles on the separate 512K input, first tested after this choice. These synthetic controls have highly uniform geometry. A single difficult cluster can disable a whole group on other inputs.

Across 786,432 head-clusters, adaptive and full hybrid produced identical CPU widths, upper bounds, anchors, pivots and keep decisions in modes A and B. FP64 checks cover every stored-key score, including the dropped clusters. Six 128K Mode B totals (ball, box and hybrid) and the two 512K GPU-resident totals match the [published CSV](https://github.com/Moissanite-Labs/kernels/blob/330d834c3586949847fd1eec7b0af3d9f077280a/studies/m1max-wdcsd-v5-1-metal/data/wdcsd_v5_1_boxed_hybrid.csv). The CSV contains aggregate counts only. The CPU uses sequential FP32 sums, its own libm and a full box reference for comparison. Device reduction order, device masks, value gather, output error, timing, traffic and power remain unverified for this policy.

## Why the comparison works

Use the stored ball radius `R` and half-widths `s bᵢ` about **the same center**. In #57, `s` is the upward-rounded binary16 scale and `b` the unsigned deviations from the BF16 centroid. In #56, `s = BScale/2` and `b = BMax - BMin` after widening the signed endpoints. Bounds and metadata must already be valid for the dequantized stored keys.

Choose any positive integer `t`. Set `dᵢ = max(t − bᵢ, 0)`, `D = ‖d‖₂`, `L = ‖q‖₁` and `H = Σ bᵢ |qᵢ|`. By Cauchy–Schwarz,

```text
H ≥ t L − D ‖q‖₂
L / ‖q‖₂ ≥ (R/s + D) / t   implies   s H ≥ R ‖q‖₂.
```

[gate.h](gate.h) uses the following more conservative integer comparison. Ceilings in the numerator are checked before storing the result. Code 255 always falls back. Code zero is invalid for a threshold.

```text
index     j = ceil((ceil(1025 R/s) + ceil(1025 D)) / (64 t))
query     a = floor(RN32(16 L̂ / Q))
dispatch  skip if max(j across clusters) ≤ min(a across heads)
```

Here `L̂` and `Q` are the computed FP32 L1 and padded L2 norms. Compute `a` once per head. Reject invalid codes before combining them. A zero capacity disables skipping. The two index passes over byte codes and the square roots belong to metadata construction. No query-dependent per-coordinate work is added inside the cluster loop.

### Floating-point contract

Use binary32 round-to-nearest, with verified reductions, square root and division. The proof covers 1–128 components with nonzero `|qᵢ|`, `s` and `R` in `[2⁻⁵⁰, 2⁵⁰]`, and codes in `[0,255]`. Check query bits before DAZ. Zeros are allowed in the query. Outside the guard or with unverified fast math, keep the original hybrid and its poison checks. All nonzero products and sums needed by the test stay normal, including scaled widths, so FTZ does not alter the comparison.

Let `δ = 2⁻¹⁴`, `γ = 1025/1024`. For at most 131 rounded operations per path, `(1 ± 2⁻²³)¹³¹` stays inside `1 ± δ`. The reductions are nonnegative. Thus `L̂ ≤ (1+δ)L`, `Q ≥ (1−δ)‖q‖₂`, the computed box is at least `(1−δ)sH` and the computed ball is at most `(1+δ)RQ`. The additive `1e−34` under the square root can only increase `Q`. Multiplication by 16 is exact. Accounting for division rounding, a successful test gives

```text
γ (R/s + D) Q ≤ (1+δ)² t L
(1−δ) s H ≥ s Q [γ (1−δ) (R/s + D) / (1+δ)² − D] ≥ (1+δ) R Q
```

The last step uses `γ (1−δ) > (1+δ)³`. Therefore the rounded minimum already equals the rounded ball. Keeping the rest of the screen unchanged preserves width-dependent padding, the lower bound, tie order and the final mask even when the cutoff is exactly equal.

This comparison concerns the implemented widths. It cannot repair an invalid upstream enclosure. For example, with `s = RN32(1/127)`, `RN32(127 s) = 1` while the exact product is `1 − 2⁻²⁸`. Preserve #56's padded arithmetic and directed checks. Never infer an unpadded real interval from a rounded product.

## What the timing receipts can tell us

[receipts.py](receipts.py) also checks a separate, retrospective layer heuristic. Use a full-length ball probe and select the hybrid engine if more than half of all head-clusters remain active. Either engine must run its complete certificate. This heuristic can change masks. It cannot justify dropping any cluster, and the timings exclude probing, index changes and routing.

| Published pairs | Faster end-to-end arm selected |
|---|---:|
| [#56 RTX graph replay](https://github.com/Moissanite-Labs/kernels/blob/bdca1932f0177c517a40e393c1b6db8d16cf4da0/studies/wd-csd-v6/GPU_BENCH_RESULTS_V6.json), K8V4 modes A and B | 12/12 |
| #56 BF16 modes A and B | 10/12 |
| #57 Metal GPU-resident primary K8V4 Mode B | 6/6 |

The two misses are RTX BF16 isotropic 128K Mode B (214.938 vs 206.746 µs, ball then hybrid) and one-sided skew 128K Mode A (3,404.390 vs 3,866.010 µs). #56 changes the index, center and pivot strategy between engines. Only #57 isolates the box.

For #57 Dory L5 at 8K, 32K, 128K and 512K, hybrid removed 0, 4, 14 and 32 additional head-clusters and took 4.77, 4.07, 35.20 and 132.29 µs longer, respectively. Those aggregates cannot predict gate coverage. The Dory weights and per-block traces are absent. Treat the 50% rule as an in-sample control pending held-out layer traces. Never feed hybrid activity back as ball activity.

## Shared inputs for the two screens

Run `python3 -I -B shared_fixture.py --emit > shared.json` to generate a small cross-device control (SHA-256 `ff5ecfa0a403ca1c55207782d325777aaedc3056c261660dc5644cc3bb46754c`). Feed the same `stored_k[1037][128]` and `q[4][128]` to each screen with one KV head, block size 32, scale 1 and margin 20. Use the same valid length for all four heads in each of the nine cases. Compare retained IDs with `hybrid_ids_by_head` in **both** modes. This is a screen-only fixture. If a builder requires V, zeros suffice.

The keys are exact BF16 and INT8 with scale one. The first 16 clusters have radius at most √8. The next 16 add a ±64 deviation orthogonal to every query, then 13 keys exercise the tail. The two centers agree by construction. A matching center scores 128, any other scores zero. The first tile supplies a lower bound above 104 when a match exists. The projected box gives nonmatching upper bounds below 65 even with the upward-rounded Metal scale and pad. Thus the margin-20 mask is unambiguous. The script checks the geometry and exact token logits. The expected IDs have yet to be tested on the devices.

## Integration checklist

1. Build and version the threshold with the stored keys, widths, scale, center and radius. Recompute on append, repack or cache reuse. Reject stale metadata and preserve poison handling. Keep validating the scale even on a skipped tile unless an immutable validated index guarantees it.
2. Start on Metal with one threshold per KV group or split. Compute a uniform GQA decision **before** the separate box prefetch. Keep all threadgroup barriers uniform. On Triton retain endpoint loads, order checks and the live-key ExactPivot upgrade. Include the byte array in [#56’s updated index checks](https://github.com/Moissanite-Labs/kernels/blob/89642c68e68b0293e2f22426106d836fc14d6571/studies/wd-csd-v6/wd_csd_v6_triton.py#L510-L536) on eager and graph replay paths. Keep its positive scale and nonnegative margin checks.
3. Preserve the original FP32 pad, partial-mask `mean_valid`, `2⁻¹²⁶ × (q_l1 × scale)` order, empty rows and inclusive `UB >= anchor − margin`. Compare upper bounds, pivots, kept IDs and FP64 violations to full hybrid, including mixed heads, ties and tail lengths.
4. Measure screen and full decode with the extra checks, synchronization and index cost included. Compare matched GPU-resident arms, hold out Dory queries and keep energy rails separate.

## Reproduce offline

From this directory, use C++17 and Python 3.10+ with the standard library.

```sh
./r4.sh
HOLDOUT=1 ./r4.sh
```

The script verifies the manifest, runs the exact oracle and receipt checks under three isolated Python modes and replays both 128K inputs. `HOLDOUT=1` adds 512K. The oracle compares the C++ gate with exact integer and rational arithmetic on 12,288 lattice cases, 128 stored-key fixtures, 512 exponent cases and five boundary cases. Additional controls include all 30,719 adjacent normal binary16 transitions, shared-load decisions, stale metadata, masked means, raw midpoint and FTZ failures.

To compare the paired extract with the original files, place the two pinned study directories under a common directory and run `./r4.sh --sources /path/to/studies`. The script verifies both source hashes before reconstructing the pairs. No network, GPU, model cache or third-party packages are needed.
