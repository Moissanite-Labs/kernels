# Dyadic Monarch rotations and episodic KV retrieval

This standalone C11 module studies where mixing, quantizing and smoothing help on
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2).
[results.json](results.json) contains the complete CPU measurement. The engineering
checks fail on incorrect results. The empirical gates in [verify_results.py](verify_results.py)
report **WIN** or **OBSTRUCTION** even when the implementation passes every check.

## Measurements

All 30 layers ran offline. FP32 teacher forcing scored **37.89682 PPL** over 4,064
labels. The largest Linux process high-water mark across the scoring and diagnostic
runs was **1,139,156 KiB (1.086 GiB)**. These are single-checkpoint measurements.

**Rotation gate — OBSTRUCTION.** Monarch won the three impulse tests and the 576D
speed and width tests. It failed the requirement to match or improve cyclic shift
on every SQNR and KL comparison. In particular 4-bit attention KL increased from
0.02510 to 0.02647. At 8 bits KL improved despite lower SQNR.

| Width | Worst crest, shift → Monarch | Reduction | Monarch Mvec/s | Shift | Disjoint | Padded |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 3.897 → 3.248 | 1.20× | 6.62 | 7.66 | 13.86 | 7.86 |
| 576 | 7.500 → 2.625 | 2.86× | 3.02 | 2.60 | 5.31 | 2.35 |
| 768 | 6.928 → 3.248 | 2.13× | 1.20 | 1.93 | 3.82 | 2.35 |
| 1536 | 9.798 → 3.368 | 2.91× | 0.70 | 1.10 | 2.35 | 1.26 |

| Bits | Rotation | K dB | V dB | Q dB | Hidden dB | KL | PPL |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | monarch | 8.877 | 8.876 | 8.887 | 9.476 | 0.45531 | 93.91 |
| 2 | shift | 8.894 | 8.865 | 8.843 | 9.626 | 0.48794 | 91.85 |
| 2 | disjoint | 8.961 | 8.890 | 9.155 | 22.634 | 0.37237 | 89.74 |
| 2 | padded | 10.011 | 9.950 | 11.228 | 18.304 | 0.27635 | 69.76 |
| 4 | monarch | 20.680 | 20.678 | 20.642 | 22.361 | 0.02647 | 40.09 |
| 4 | shift | 20.687 | 20.685 | 20.661 | 20.686 | 0.02510 | 39.58 |
| 4 | disjoint | 20.672 | 20.682 | 20.568 | 31.190 | 0.02617 | 39.50 |
| 4 | padded | 21.883 | 21.912 | 23.014 | 19.194 | 0.01940 | 39.28 |
| 8 | monarch | 31.821 | 31.817 | 31.400 | 31.174 | 0.00269 | 38.11 |
| 8 | shift | 31.945 | 31.880 | 31.491 | 35.907 | 0.00506 | 38.26 |
| 8 | disjoint | 32.042 | 31.977 | 31.492 | 42.626 | 0.00659 | 38.07 |
| 8 | padded | 32.935 | 32.924 | 33.923 | 35.192 | 0.00273 | 38.21 |

**Temporal gate — WIN against med3, OBSTRUCTION against unsmoothed KV.**
At both bit widths φ₂ reduced key and value MAE and RMSE relative to med3.
Against centered KV, φ₂ lost recall, increased KL and worsened perplexity.
It also lost on low-frequency value means. DPCM did improve block-mean value
RMSE, at a cost in PPL. Neither complex frame reversed the retrieval loss.

| Bits | Filter | K MAE | K RMSE | V MAE | V RMSE | Mean V RMSE | R@16 | PPL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | centered | 0.2849 | 0.3653 | 0.2415 | 0.3495 | 0.1038 | 0.8216 | 58.48 |
| 2 | dpcm | 0.2856 | 0.3677 | 0.2369 | 0.3448 | 0.0915 | 0.8219 | 67.55 |
| 2 | ema | 0.4410 | 0.5948 | 0.3803 | 0.5617 | 0.1061 | 0.6951 | 377.63 |
| 2 | med3 | 0.5049 | 0.7051 | 0.4347 | 0.6596 | 0.1411 | 0.6205 | 659.66 |
| 2 | phi2 | 0.3908 | 0.5327 | 0.3361 | 0.5042 | 0.1057 | 0.7295 | 195.73 |
| 2 | frame4 | 0.3919 | 0.5320 | 0.3371 | 0.5035 | 0.1055 | 0.7277 | 199.70 |
| 2 | frame8 | 0.3920 | 0.5320 | 0.3371 | 0.5035 | 0.1055 | 0.7281 | 199.66 |
| 3 | centered | 0.1314 | 0.1683 | 0.1114 | 0.1611 | 0.0418 | 0.9112 | 40.65 |
| 3 | dpcm | 0.1308 | 0.1686 | 0.1086 | 0.1583 | 0.0401 | 0.9138 | 41.36 |
| 3 | ema | 0.3762 | 0.5239 | 0.3270 | 0.4920 | 0.0694 | 0.7255 | 209.75 |
| 3 | med3 | 0.4546 | 0.6594 | 0.3929 | 0.6128 | 0.1208 | 0.6458 | 422.12 |
| 3 | phi2 | 0.3069 | 0.4430 | 0.2661 | 0.4162 | 0.0655 | 0.7716 | 127.40 |
| 3 | frame4 | 0.3092 | 0.4421 | 0.2682 | 0.4153 | 0.0646 | 0.7719 | 126.34 |
| 3 | frame8 | 0.3093 | 0.4420 | 0.2683 | 0.4152 | 0.0646 | 0.7736 | 127.12 |

**Phase gate — WIN near zero, OBSTRUCTION globally** using a stated 0.001 rad
error budget. At 0.5 rad the error was 0.0000427571 rad. Raw error first reached
0.001 at 0.9466994218 rad and 0.01 at 1.5282135616 rad. Reduction starts at π/2,
where the two absolute errors coincide at 0.0113749679 rad. The sweep maximum
fell from 3.141438 to 0.011375 rad. Even the reduced domain exceeds that budget.

**Retrieval — correct reuse, substantial lost attention.** All 1,024 eviction
slots were reused without rebuilds or stale IDs. Eight TSan readers matched all
native candidate IDs and KV payloads. Partial sums stopped 57 of 41,469 visits
early. Two query coordinates saturated. P99 graph search was **35.159 µs**.
Raw SQ8 recall@16 was 76.51%. NVFP4 reranking raised this to 79.64% against all
keys and 84.38% against survivors. Age eviction retained only 45.05% of attention
mass. The returned set captured **15.76%** versus 68.13% for the exact top 16.
Weighted recall was 25.34%. Reverse KL was 2.3112 nats, conditional KL 0.01324
and attention-output RMSE 0.3502. ID overlap alone overstates usefulness here.

## Reproduction

From this directory, use Linux x86-64 with AVX2 and FMA, GCC, pthreads and Python 3.11+.
The root build is independent. CI needs no model, tokens, Python packages or downloads
of test data. It compares all deterministic spike diagnostics and evaluates the saved
measurement. Rates and latencies depend on the host.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 WEIGHTS=0
make check
build/bench_rotation > build/micro.json
python3 -I -B verify_results.py results.json build/micro.json
python3 -I -B check_tree.py
```

For a fresh live measurement, use a local snapshot directory containing
`model.safetensors`, `config.json` and `tokenizer.json`. Set `MODEL_DIR` to that
directory. The replay uses NumPy, tokenizers and PyArrow. It reads the cached
[WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
validation and test Parquets. An optional `--wiki` overrides the dataset directory.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 WEIGHTS=0
make check
python3 -I -B bench_smollm2_live.py --model "$MODEL_DIR" > build/live.json
python3 -I -B verify_results.py build/live.json
```

The reference host was an Intel Core i9-11900H with GCC 16.2. The live run used
Python 3.12, NumPy 2.5.5 with three OpenBLAS threads, tokenizers 0.23.3 and
PyArrow 26. The microbenchmark uses one thread, four hot input vectors, a warmup
and seven interleaved samples per arm. It reports the median forward rate including
the input copy. Each arm uses the same signs, seed 42. Worst crest is the maximum
peak/RMS over **every** basis vector at the stored width. C tests compare all 224
shapes against explicit integer Walsh characters and check forward and inverse.

## Model and comparisons

* The replay verifies SHA-256 for the BF16 weights, tokenizer and both token arrays.
  It expands one tensor at a time into FP32 and evaluates all 30 causal Llama layers,
  nine query heads, three KV heads, RMSNorm, SwiGLU, split-half RoPE and tied logits.
  Attention uses 128-token query tiles and vocabulary scoring uses 64-token tiles.
  The process checks Linux high-water RSS against 1.3 GiB. No framework dispatch,
  weight export or persistent activation cache is involved.
* Join the text rows with two newlines, tokenize without special tokens, and take 128
  tokens at floor(j times stream length / 32) for j from 0 through 31. Validation
  supplies a fixed per-layer mean pre-RoPE key (the least-squares constant bias).
  Restore the bias at each position, including its RoPE phase. Each teacher-forced
  test window has an independent causal mask and 127 labels. Every setting reruns
  the entire network so errors propagate between layers.
* For controlled codec comparisons freeze clean activations on test windows 0, 8,
  16 and 24. Aggregate squared signal and error over layers before taking dB.
  K signal power uses centered keys, with error measured after rotation back into
  model space and RoPE. Crest uses quantizer inputs. Attention KL in nats compares
  exact binary64 reference dots divided by 8 with FP64 evaluation on decoded inputs
  at the last query of each window, all heads and layers (1,080 distributions).
  Softmax and log use ordinary floating point. Recall counts top-16 ID overlap.
* Rotation arms perturb pre-RoPE Q, centered pre-RoPE K and V. Hidden-state SQNR
  is a separate diagnostic. Temporal arms keep Q clean and operate on centered
  **post**-RoPE K and V in causal blocks of 16. Each uses the same Monarch codec.
  The centered control omits filtering. DPCM feeds back a half-weight EMA of the
  decoded history and codes the innovation. EMA directly codes the filtered signal.
  Block-mean errors compare decoded and clean means on the same 16 tokens.
* For every group of 16, use peak-initialized nearest codes, refit the scale to
  `dot(y,q)/dot(q,q)` in binary64 (zero for an all-zero code), then round to
  nonnegative E4M3FN with a per-row FP32 multiplier. Codes are packed as symmetric
  odd levels at 2 and 3 bits, NVFP4 E2M1 at 4 bits, and symmetric SQ8 at 8 bits.
  The scales add 0.5 bits per stored scalar and 32 bits per row. The comparison
  matches code precision per transformed scalar. Padding increases total bytes.
  At 4 bits the 192D and 576D rows cost 112 and 328 bytes, while the padded
  256D and 1024D rows cost 148 and 580 bytes. This excludes shared bias and signs.

## Kernel contracts

### In-place rotation

[`monarch_dyadic_fwht.h`](csrc/monarch_dyadic_fwht.h) accepts d = B L, L in
{32, 64, 128}, 1 ≤ B ≤ L. Each lane i moves from block b to (b + i) mod B.
For 9×64, shift the first seven lanes of octet j by j blocks and its last lane
by eight blocks. This gives seven or eight contributions per destination with
register blends. Generic rotations use cycle leaders. The caller owns d immutable
signs. There is no dimension-sized work buffer. The API assumes finite input
with enough exponent headroom for unnormalized butterflies.

With W the unnormalized block Walsh matrix, D1 the sign diagonal and D2 its
reverse, the forward map is W D2 Π W D1 / L. The transpose reverses order and
inverts Π. A single dyadic scale is exact in range. FP32 additions still round.
`mv_numerator` instead returns an exact signed integer numerator with denominator L,
rejecting inputs above floor(INT32_MAX / L²) in magnitude before mutation.

[`verify_exact_q.py`](verify_exact_q.py) checks the Gram matrix of each Walsh
factor, the complete bijection and per-destination counts. Since WᵀW = L I and
both sign diagonals square to I, the two Walsh factors cancel the squared
denominator exactly. A destination with h incoming impulse coefficients has
energy h/L. This guarantees block coverage even if individual coordinates cancel.
A cyclic half-block shift reaches exactly two blocks for B ≥ 3 and hence at most
2L coordinates. The legacy source uses that path for non-power-of-two multiples
of 128. The 64-wide shift here extends its rule to the model widths for a direct
comparison. At L = 64 both legacy normalizations are exactly 1/8.

### Causal cut smoothing and phase

[`variational_phi2_kv.h`](csrc/variational_phi2_kv.h) uses a backward step A
with absorbing first token. The geometric resolvent p(I − (1−p)A)⁻¹ updates
each threshold probability as h ← (1−p)h + p 1[x > cut]. Integrate the sorted
gaps against 2h² below 1/2 and 1−2(1−h)² above, or 3h²−2h³ for med3.
With t = 2 the respective p values are 1/2 and 1/3. The model chain is a
causal filter. Stationary-chain cotype bounds do not predict its language loss.

Up to 16 tokens a direct ordered prefix avoids tree overhead. Longer inputs use
sorted ranks and a lazy interval tree for the first three survival moments.
Each token requires two affine range updates and at most one threshold crossing.
Total cost is O(d n log n) with O(n) scratch for fixed M. Each frame projects onto
angles rπ/M, filters, then synthesizes with weight 2/M. SmolLM2 pairs channel i
with i+32 inside each 64D head. The API also supports adjacent pairs.

The independent quartic SOS check gives sharp K = 8 for φ₂. For the same remainder
the cubic has sharp **K = 18**. Its derivative is at most 3/2 times the φ₂ derivative.
Scaling the squared bound gives 18, attained in the limit by the two cuts
(x,x) perturbed by (x²,−x²) as x decreases to zero. The older 108 is an upper
bound, so 108/8 compares certificates. The sharp ratio here is 18/8. Likewise
3024 and 32 are published real cotype upper bounds. The complex bound 52 uses
M = 20 in the cited construction. For M = 4 or 8 the frame factor is
2/(M sin(π/(2M))), tending to 4/π.

`mv_pade` evaluates the rational [2/2] sine/cosine pair in homogeneous coordinates
to bound intermediate magnitudes. Its unit norm is a polynomial identity over
the rationals. `mv_half_turn` reduces by the nearest multiple of binary64 π
and restores the sign. The sweep tests 65,537 points from −1024π to 1024π.
The raw unwrapped phase error has derivative x⁴/(x⁴+12x²+144) on [0,π],
so bisection isolates unique first crossings. Range reduction loses precision for
very large arguments. The model itself uses its native sinusoidal phases.

### Graph, eviction and exact dots

[`merit_monarch_sq8_router.h`](csrc/merit_monarch_sq8_router.h) packs a 32-bit
generation above a 32-bit physical slot. Delete invalidates handles immediately.
Insertion increments the generation and retires exhausted slots. Reverse lists
remove incoming edges locally. Prim spans up to 24 incident neighbors and each
non-root can retain a protected parent alongside 12 sorted α-RNG neighbors
(α = 6/5). Chronological links keep every live node reachable. Search is approximate.
The four-way SQ8 prefix rejection is lossless **within that search**. It rejects
only when the prefix strictly exceeds the bound, preserving ties. The signed
accumulator is safe through 32,768 coordinates of difference at most 255.

Mutations require exclusive ownership. Concurrent readers each supply a private
workspace on a quiescent graph. The live run pipes a temporary trace to eight
TSan readers and checks all 64 candidates per query against native results.
The CI stress test also compares bounded with unbounded search and exercises
65,536 reuse cycles, exhaustion, reverse edges and stale payload rejection.

The stream uses positions 0–3071 of one continuous test passage at layer 15
(zero based). After the initial 2,048 fills, each new token replaces the oldest
slot. The next 128 queries cycle through all nine heads against the frozen
3,072-token history. Each query occupies its actual KV group with zeros elsewhere.
Monarch preserves the 192D dot. A 32-lane lift makes key norms equal for
squared-L2 routing. The initial fill fixes radius and SQ8 range with 25% headroom.
Later keys outside either bound fail the run. Queries are normalized before SQ8.

Each slot holds a 224-byte SQ8 index row, 224 bytes of packed NVFP4 KV and graph
metadata (248 bytes on this host). The replay checks all slot bytes, decodes
the live cache and reranks the beam of 64 by decoded logits. P99 times the
native graph search alone, excluding preprocessing, decode, reranking and TSan.
Recall@16 reports overlap with the full top 16. Weighted recall uses their exact
probability mass as weights. Mass@16 counts the absolute full-distribution mass
of the 16 returned tokens. KL(full ‖ routed) is infinite because eviction removes
positive support. The reverse direction is finite. Conditional KL renormalizes
the reference on the retrieved set to isolate logit distortion.

[`ozaki_exact_dot.h`](csrc/ozaki_exact_dot.h) separates the signed INT8 CRT kernel
from the arbitrary binary64 oracle. Centered Garner reconstruction uses the
eight coprime moduli 127, 125, 121, 119, 113, 109, 107, 103. The product is
31,029,302,227,895,125. The measured maxima A and B give a safe limit
floor((M−1)/(2AB)). With the first three moduli, 59 products of 127² fit and
60 wrap from 967740 to −953135 without the guard. The floating oracle accumulates
exact significand products in separate positive and negative 4,608-bit banks with
unit 2⁻²¹⁴⁸, subtracts and rounds once to nearest, ties to even. It allocates no
heap and assumes IEEE interchange layout with native integer byte order.

## Sources and credit

Independent C11 implementations from the formulas and algorithms in the following
papers and read-only reference projects. No upstream kernels or model files are
vendored.

* [h1neolzr7f/veric-systems](https://github.com/h1neolzr7f/veric-systems/tree/8182504ecfaf262d7f71728442216745b7ddd3ec/include)
  (Apache-2.0), especially `vs_crouting.h`, `vs_merit_graph.h` and `vs_ozaki_crt.h`.
  See [Z. Li, S. He et al., CRouting](https://arxiv.org/abs/2509.00365),
  [Z. Wu, J. Jin, P. Cheng, W. Ni, H. Li, L. Chen, J. Yao, J. Song and H. T. Shen, MERIT](https://arxiv.org/abs/2607.29173),
  [T. Zhang, A. Padaki, J. Liang, Z. Ives and E. Waingarten, Prune, Don't Rebuild](https://arxiv.org/abs/2602.08097),
  and [Shota Kawakami and Daisuke Takahashi, Improved Scaling for Fast Mode of Ozaki Scheme II](https://arxiv.org/abs/2606.29129).
* [litangking, yv bian, hanhai bei, freeman, 12gg, YAN SANG, JKLORI, zorda and Jasm1ne](https://doi.org/10.5281/zenodo.24831973),
  variational optimality, Ball's extension problem and metric Markov cotype.
  The [numerical probe](https://github.com/h1neolzr7f/litang-academic-club/blob/edb4af7f83b138f4fa93e5a5a0ae860d9c1dbebd/papers/sharp-ball-l1-cotype-lean/scripts/probe_sharp_ball_cotype.py)
  describes the quartic remainder and Grünbaum–Rutovitz frame.
* [Theta-Apex contributors, Egg 35](https://github.com/h1neolzr7f/theta-apex/blob/28d80db45af728743918ba6a3905df886528785c/src/theta_apex/egg35_haar16.py)
  (MIT) for group-16 MS-EDEN and
  [litangking, GeoVec](https://github.com/h1neolzr7f/geovec-math-flow/blob/c766c4026de6b084bc4fe2bc3b8bdaba6844d8c9/lean/PadeMorozovGeoVec.lean)
  (MIT) for the rational Padé pair.
