# WD-CSD single-token decode

The certificate concerns **selection on the actual cache**. The engine bounds every
live score and limits the probability lost to pruning. An exact geometric
enclosure does not imply an exactly rounded attention output. The primary result
is FP32, including for BF16 input. See [R4.stdout](R4.stdout) for the numerical
results and the assembler resource table.

## Integration

```python
from fused_wd_csd_decode import build_index, decode, margin_for_mass, quantize_kv

# Precluster into contiguous runs, applying the same permutation to K and V.
index = build_index(k0, v, cluster_size=32, use_box=True, key_bias=b_k)
margin = margin_for_mass(k0.size(-2), 5e-7)
out, selection = decode(q, index, margin=margin, split_k=8, return_selection=True)

ki, vi, ks, vs = quantize_kv(k0, v, cluster_size=32, per_token=False)
qindex = build_index(ki, vi, cluster_size=32, k_scale=ks, v_scale=vs)
out_int8 = decode(q, qindex, margin=margin, split_k=8)
```

* Q has shape `[B,Hq,D]`. K and V have shape `[B,Hkv,N,D]` or `[Hkv,N,D]`
  for B=1. Each contiguous group of `G=Hq/Hkv` heads shares one KV head.
  Supported D are 64 and 128, cluster sizes 32 and 64, and N from 1 to 131072.
  K and V strides are independent. The index builder checks signed 32-bit offset
  limits. Q is made contiguous in FP32. The default scale is 1/√D.
* The last run may be short. Optional int32 `lengths[B,Hq]` selects a valid
  prefix of the **packed** order. A zero length means all logits are masked
  to −∞ and the output is defined as zero. All stored entries must be finite.
  For reordered autoregressive history, pack only eligible history or preserve
  prefix semantics. This interface handles neither arbitrary token masks nor
  position-dependent additive logit terms.
* FP16, BF16 and FP32 KV use no scales. Symmetric INT8 uses two positive
  FP32 multipliers of shape `[...,C]` or `[...,N]`. The index and gather both
  use the same rounded FP32 product. Quantization error against another cache
  is separate. Construction is chunked. It borrows KV storage, so rebuild on
  change, including after appends. Version counters detect ordinary in-place
  changes. Inference tensors and writes through external aliases require
  caller-enforced immutability.
* Construction, calibration and packing run outside the hot path. The two main
  launches share a stream. The optional third launch combines splits. No count
  is inspected on the host. Input range checks on CUDA use asynchronous device
  checks. Only the first `active_count[b,h]` entries of each ID row are defined.
  `return_selection=True` additionally stores the lower bounds for audit.

## Offline congruence and bias

For column vectors, let A and B be the regularized query and within-cluster
key second moments. The positive solution of M A M = B is
M = A⁻¹ᐟ² (A¹ᐟ² B A¹ᐟ²)¹ᐟ² A⁻¹ᐟ² = A⁻¹ # B. The supplied calibrator also
normalizes the metric and clamps its spectrum to control conditioning.
Use its convention M_guarded = L_q L_qᵀ and L_q L_k_inv = I.
`fold_nope` computes W′q = L_qᵀ Wq and W′k = L_k_inv Wk in FP64 once per
projection, sharing the pair across a GQA group. Thus q′ᵀk′ = qᵀk.
A nonsymmetric factor needs the transpose. Append biases as projection columns
when folding. No matrix multiply is added to decode.

A general matrix cannot cross QK normalization or RoPE. For a positive
diagonal C with equal entries in each rotating plane, CR(t) = R(t)C at every
position. Multiply post-normalization γq by C and γk by C⁻¹. Factors cancel
even at different positions. `fold_rope_gains` checks split-half or interleaved
pairing and supports a nonrotary suffix. A shared gain tensor requires a shared
transform. Casting the folded weights or activations can change the scores.

The logical key is k₀ + b_k for an optional FP32 `[Hkv,D]` constant in final
key coordinates. Supply k₀ directly. The additive s qᵀb_k cancels from softmax,
both endpoints and the threshold. No subtraction from rounded keys is needed.
A pre-RoPE bias that rotates with position is generally ineligible.

## Enclosure and FP32 safety

Write s for the positive scale and xᵢ = s qᵀkᵢ. Each cluster stores the FP32
mean μ and outward-rounded radius r = maxᵢ ‖kᵢ−μ‖₂, with optional coordinate
widths bⱼ = maxᵢ |kᵢⱼ−μⱼ|. Compute residuals from the **stored** mean in FP64.
Ignore padding in the count and residual maxima. The binary64 residual norms
use at most 128 squares and additions per row. Their relative error is below
2⁻⁴⁰, by the usual γₙ = nu/(1−nu) with u=2⁻⁵³ and n≤260. Nonzero binary32
residuals squared remain normal in binary64. Inflate by 1+2⁻⁴⁰ and round upward
to FP32. This encloses even values that round down under nearest conversion.
Storage per cluster is 4(D+1) bytes, or 4(2D+1) with the box.

Cauchy–Schwarz and the triangle inequality give

    h = min(‖q‖₂ r, Σⱼ |qⱼ| bⱼ)        (ball alone if no box)
    s(qᵀμ − h) ≤ xᵢ ≤ s(qᵀμ + h)
    Σⱼ s |qⱼ kᵢⱼ| ≤ s(Σⱼ |qⱼ μⱼ| + h).

The second inequality also holds for the ball because it bounds the sum of
absolute coordinate products of q and the residual. It matters under severe
cancellation. The implementation reduces FP32 elementwise products with
contraction disabled. There is no tensor-core or BF16 dot. Let u=2⁻²⁴,
t=D u, and use h₀ with the norm replaced by √(Σ qⱼ² + 10⁻³⁴).
Set S = 1 + s(Σ |qⱼ μⱼ| + h₀). The implemented endpoints are

    mid = fl(s fl(Σ qⱼ μⱼ))
    w   = fl(s ĥ₀)
    Ŝ   = fl(1 + fl(s fl(Σ |fl(qⱼ μⱼ)|)) + w)
    pad = fl(32 t Ŝ)
    LB  = fl(fl(mid − w) − pad)
    UB  = fl(fl(mid + w) + pad).

Here is a conservative error budget in units of S. It assumes round-to-nearest
binary32 elementary operations, at most 4u relative error for square root,
finite inputs bounded by 2⁵⁰, INT8 scales in [2⁻¹²⁰, 2⁵⁰/127] and scale in
[2⁻²⁰, 2¹²]. This also allows code −128, with dequantized magnitude below
2⁵¹. Products, norms, partial sums, shifted scores and the value accumulator
stay below overflow even at N=131072.

1. A product followed by at most D−1 additions, scaling and scale conversion
   costs at most γ_(D+2) times the absolute sum, below 2t. This applies to
   the midpoint and the nonnegative sums. The ball has one additional
   addition, a square root and a radius product. Its relative error is below
   3t for normal arithmetic. Taking the smaller of two such nonnegative
   estimates preserves the relative error envelope.
2. Even if subnormals flush, at most 2D terms of size 2⁻¹²⁶ can be lost in
   the sum of squares, below 0.031 of the added 10⁻³⁴. Thus the norm floor
   dominates these losses for a lower estimate of h. For bounding Ŝ from
   below allow this entire 3.1% as well. In ordinary dots even 4D flushed
   operands of magnitude 2⁻¹²⁶ multiplied by 2⁵⁷ and by s cost less than
   10⁻¹³ absolutely. The unit in S covers that loss.
3. Consequently Ŝ ≥ 0.95 S. Before the pad, an endpoint can err inward
   by at most 7t S including the final sum. Rounding the pad and the final
   signed addition costs less than 2t S. The remaining outward slack exceeds
   20t S on each side. This covers the FP32 token dot as well as the real dot.
   The proof uses one-sided errors for the norm floor, which can only widen
   the real enclosure.

The screen takes the greatest live LB, a, and keeps UB ≥ fl(a−m).
A discarded FP32 UB is strictly below the real a−m since it is at most the
predecessor of the rounded threshold. Margins are rounded upward on input.
Inactive runs have both bounds set to −∞ and are excluded explicitly. One
CTA processes a query row in tiles of 16 clusters. After a CTA barrier it
rereads UB scratch, performs ordered prefix sums in groups of 128, and writes
compact IDs and a count. No atomics or host selection are involved.

Stage 2 subtracts the **same** center μₚ of a maximizing LB cluster from
every active key before taking its FP32 dot. The shift s qᵀμₚ cancels exactly
in real softmax. It reduces loss of significance for close, large logits.
The extra subtraction and the reduction cost less than 4t(S_c+Sₚ) in
absolute error on any shifted dot, by the same γ bound. Comparing a dropped
token with one in p costs at most 4t S_c + 12t Sₚ, within the two endpoint
slacks. Thus the gap also holds for a hypothetical dense evaluation using
the same FP32 shift. The exposed LB and UB are in unshifted, bias-free units.

## Softmax certificate and numerical limits

Let P be the number of dropped tokens and A the number of live tokens in
the cluster attaining a. Every dropped logit is strictly below a−m, and A≥1
live logits are at least a. Its cluster survives. Dividing the omitted weight
by the total gives

    p_drop ≤ P exp(−m) / (A + P exp(−m)) ≤ N exp(−m).
    m = log(N/δ_mass)  ⇒  p_drop ≤ δ_mass.

For a zero budget keep all live runs. `margin_for_mass` rounds conservatively
and avoids overflow for tiny δ. At N=131072 the loose budgets for m=15,18,20
are about 0.0401, 0.00200 and 0.000270. A fixed margin alone cannot ensure
either requested absolute tolerance.

Put p=p_drop. The sparse probabilities equal the dense probabilities divided
by 1−p on the retained set and zero elsewhere. Thus their L1 distance is
p+p=2p. Write o_K and o_P for the conditional means on each set. The
dense output is (1−p)o_K + p o_P. For r=1 or ∞, let Vᵣ=maxᵢ ‖vᵢ‖ᵣ. Then

    ‖o_sparse − o_dense‖ᵣ = p ‖o_K − o_P‖ᵣ ≤ 2 Vᵣ p ≤ 2 Vᵣ δ_mass.
    m ≥ log(2 N Vᵣ / η)  suffices for exact-arithmetic pruning error ≤ η.

For V∞≤1 this gives the requested 2δ_mass bound. Unit coordinate bounds
alone give 2Dδ_mass in L1. If p=0 or all entries are masked the error is
zero by construction. For an individual coordinate, p times its value range
is another bound. Softmax evaluation, accumulation, quantization, folding
roundoff and any final output cast require separate error budgets.

The suite exercises two limits explicitly.

* At N=2049, set 2048 logits to zero and the last singleton to m+0.25.
  Set the values to −1 and +1 respectively. The earlier clusters can all
  be discarded. Error is 2·2048/(exp(m+0.25)+2048), greater than 1e−4
  at m=15 and 1e−6 at m=20. The mass-budgeted rerun meets both targets.
* Rounding to BF16 is discontinuous at midpoints. In mixed stress case 56
  at m=15 the FP32 output error is 4.80e−7. Casting both results to BF16
  gives a 2.44140625e−4 difference. Even without any pruning, FP32
  accumulation can cross a BF16 boundary relative to FP64. The engine
  returns FP32 to preserve the smaller error. The dedicated BF16 test
  compares like-for-like BF16 results with an unpruned launch and separately
  with a rounded FP64 oracle.

## Sparse online reduction

Each program visits compact positions j, j+S, … below the row count for
split j of S. It loads keys, values and any scales only for those clusters,
masking tokens past the prefix. For previous maximum m, unnormalized sum z,
and unnormalized vector v, merge each score tile x and value tile V as

    m′ = max(m, max x)
    t = 0 if m′ = −∞ else m′
    α = exp(m−t), w = exp(x−t)
    z′ = α z + Σ w, v′ = α v + wᵀV.

Initialization is (−∞,0,0). By induction these states are the partial sums
with the maximum subtracted. A fully masked tile stays empty. Split reduction
uses the same shift with the maximum of partial maxima and weights each
partial z and v before forming the ratio. A zero denominator uses divisor
one. No expression evaluates −∞−(−∞). Split factors 1, 2, 4, 8 and 16 are
supported. S=8 exposes 256 gather programs at B=1 and Hq=32 on the stated
48 SMs. Very sparse rows may favor fewer splits.

## Memory bandwidth roofline

The requested planning geometry is B=1, R=32 query heads, J=8 KV heads,
D=128, Bc=32 and S=8. The cached BF16 Dory model actually has R=24.
The following model counts logical global bytes for one layer. It applies
to the mobile device's off-chip GDDR bandwidth. Let β denote bytes/s.
The bandwidth-only time is bytes/β. For concrete units the table assumes
β=448·10⁹ bytes/s. This is a scenario parameter. No device rate was measured.

Let C=N/Bc, F be full surviving clusters per row, and X the number of
independent KV and metadata streams. X=8 assumes identical selections and
perfect four-way reuse of KV, scales and summary streams. X=32 assumes
independent reads. Count list and split traffic for all R rows in both cases.

    dense BF16 = 4 X N D + 4 R D
    metadata   = X C (8D + 4)
    lists      = R (8C + 8F + 8)
    io         = R (8D + S(8D + 8))
    splits     = 8 R S (D + 2)
    fixed      = metadata + lists + io + splits
    WD BF16    = fixed + 4 X F Bc D
    WD INT8/c  = fixed + 2 X F Bc D + 8 X F
    WD INT8/t  = fixed + 2 X F Bc D + 8 X F Bc

Dense Q and output are BF16. Sparse Q and output are FP32. Metadata includes
the box. Subtract 4XCD bytes for ball-only. Lists include UB and ID write/read
pairs plus the count and pivot writes. I/O charges one screen Q read, output
write, and Q, pivot center, index and count reads per split. Splits count both
writes and reads of raw accumulators and scalars. These equations apply to
the timed kernel path with no LB export. They omit input preparation, checks,
packing, index construction, allocator, transactions, cache effects beyond
X, synchronization, dispatch and compute. In particular, the physical bytes
at the DRAM pins depend on the access pattern and cache state.

[roofline.py](roofline.py) generates exact bytes / illustrative µs for F=C/4.
The 75% pruning assumption is a sensitivity point. Use measured active counts
for a prediction. When sparsity disappears, BF16 sparse traffic exceeds dense.

| X | N | Dense BF16 | WD BF16 | WD INT8/c | WD INT8/t |
|---:|---:|---:|---:|---:|---:|
| 8 | 8K | 33,570,816 / 74.93 | 11,139,328 / 24.86 | 6,949,120 / 15.51 | 7,076,096 / 15.79 |
| 8 | 32K | 134,234,112 / 299.63 | 42,866,944 / 95.69 | 26,106,112 / 58.27 | 26,614,016 / 59.41 |
| 8 | 64K | 268,451,840 / 599.22 | 85,170,432 / 190.11 | 51,648,768 / 115.29 | 52,664,576 / 117.55 |
| 8 | 128K | 536,887,296 / 1198.41 | 169,777,408 / 378.97 | 102,734,080 / 229.32 | 104,765,696 / 233.85 |
| 32 | 8K | 134,234,112 / 299.63 | 42,621,184 / 95.14 | 25,860,352 / 57.72 | 26,368,256 / 58.86 |
| 32 | 32K | 536,887,296 / 1198.41 | 168,794,368 / 376.77 | 101,751,040 / 227.12 | 103,782,656 / 231.66 |
| 32 | 64K | 1,073,758,208 / 2396.78 | 337,025,280 / 752.29 | 202,938,624 / 452.99 | 207,001,856 / 462.06 |
| 32 | 128K | 2,147,500,032 / 4793.53 | 673,487,104 / 1503.32 | 405,313,792 / 904.72 | 413,440,256 / 922.86 |

## Compiler, hardware and reproduction

Set `FLA_TILELANG=0` before importing any model or FLA code, including on
Hopper. The module defaults the flag to zero, rejects a conflicting setting
and requires Triton ≥3.7.1. No FLA or TileLang path is used. SM86 binaries
are target-specific. Recompile and repeat the resource and numerical audits
before enabling another architecture. No Hopper execution was performed.

`offline_sm86.py` isolates each compilation run from the interpreter, blocks
driver discovery, and passes `GPUTarget("cuda", 86, 32)` explicitly. It
checks the PTX target, entry, thread count, FP32 arithmetic, lack of tensor
core and reduced-precision dot instructions, and an unloaded ELF cubin.
It parses the bundled assembler's actual allocation and both spill counts.
Shared bytes combine Triton dynamic bytes and assembler static bytes.
The per-block gates are 99 KiB and 65536 registers including warp allocation
rounding. Screen and reduction use four warps. The 128×64 gather uses eight
after four warps showed spills. Other gathers use four. The 89 tested
specializations include the planned benchmark, both dimensions and cluster
sizes, masked tails, unaligned strides and both scale modes. Other JIT
specializations can allocate different resources. The launch configuration
has not been tuned on silicon.

Run from this directory with the installed environment.

```bash
export CUDA_VISIBLE_DEVICES="" TRITON_INTERPRET=1 FLA_TILELANG=0
PY="$HOME/.venvs/aletheia-gpu/bin/python3"
tmp=$(mktemp -d)
"$PY" -I -B test_wd_csd_decode_cpu.py > "$tmp/base"
"$PY" -I -O -B test_wd_csd_decode_cpu.py > "$tmp/opt"
"$PY" -I -B -W error test_wd_csd_decode_cpu.py > "$tmp/warn"
cmp "$tmp/base" "$tmp/opt" && cmp "$tmp/base" "$tmp/warn" && cmp "$tmp/base" R4.stdout
sha256sum --check SHA256SUMS
```

The interpreter audit checks both interval endpoints against every valid
token, strict discard gaps, compaction, probability mass, L1 and L∞ errors
and both margins. It traces unmasked KV addresses for a last-token survivor
and forces a fully masked gather tile. The 200 mixed cases include N through
131072, two batches, 32/8 GQA, quantized and floating caches, sharp ties,
outliers, strided views, and nonmultiples. Another 200 queries compare BF16
results with values normalized in L1 before conversion. These checks sample
the supported domain. They do not exhaust all inputs or simulate GPU
instruction scheduling.

`real_dory_cpu.py --time` times the CPU projection, calibration, decode and
audit together, with timing on stderr. The BF16 fixture loads the pinned
NVIDIA Dory snapshot, direct embeddings of synthetic IDs, L5 normalization
and all four L5 projections. It bypasses preceding layers and uses a disjoint
calibration slice. The pinned L5 has 24/8 GQA. At the native scale and
margin 20 it retained every cluster. The separate synthetic correlated test
retained all eight 16-bit passkeys while skipping 455 of 512 clusters. The
earlier engine's witness-based results use a different anchor and workload.

For the later live run, use the guarded command at the top of
[bench_wd_csd_decode_gpu.py](bench_wd_csd_decode_gpu.py) **after Stage 3
releases the device**. The heavy guard must own the inherited flock.
The benchmark checks the GPU identity, audits same-storage FP64 parity,
then times dense BF16 SDPA and both sparse arms. Use `--per-token` to
switch the INT8 arm. It reads NVML energy or integrates power when available.
After the CUDA child exits, its parent requires global used VRAM below
50 MiB. Latency, energy, real GPU register occupancy and teardown remain
unmeasured.
