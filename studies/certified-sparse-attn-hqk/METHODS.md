# Certified sparse decode on Qwen2.5

## Reproduction

Run from this directory in the local offline environment. The wrapper selects the aletheia-gpu interpreter with -I -B, disables bytecode, uses expandable CUDA segments and HF offline mode, and requests the heavy pool with idle GPU enforcement. It checks processes and memory on exit. Logs and intermediate BF16 tensors stay one level above this directory.

```bash
set -euo pipefail
mkdir -p ../replays
p="$HOME/.venvs/aletheia-gpu/bin/python3"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
src=../../civ_strike4_triton_wdcsd_arch_genesis/replays
./gpu.sh tomography_real_kv.py "$src" > ../tomo.log 2>&1
"$p" -I -B head_roles.py "$src"
"$p" -I -B -c "import runpy;runpy.run_path('report.py')['geometry']()"
cp geometry.json prior_geometry.json
cp frontier_pct.csv prior_frontier_pct.csv
./gpu.sh verify_aabb_bounds.py > ../verify.log 2>&1
./run_suite.sh
"$p" -I -B replay_delta.py "$src"
"$p" -I -B report.py
# Regenerate the explorer after both corpus.csv and hqk.csv are available.
"$p" -I -B explore.py
```

The first two steps use the original six dense-branch BF16 replays, with input digests in prior_geometry.json and summaries in prior_frontier_pct.csv. The benchmark repeats tomography on freshly generated inputs before graph timing. These supply geometry.json, heads.csv and all current diagnostic summaries. The prefill MLP runs in chunks of at most 1024 tokens to bound memory, which can change BF16 rounding from the original prefill. replay_delta.json compares the two sets of tensors directly. Without the earlier replays, use `./gpu.sh trajectories.py 0.5B --generate` and the same command with 1.5B before tomography and set src to ../replays. This regenerates dense inputs from the local base weights. Use an empty intermediate directory for a fresh experiment. Completed cases and whole corpus segments resume from disk. Checksums authenticate the shipped run, not a new run with variable times and power.

The 8 GiB GPU cannot hold the cached 4B candidates as full resident BF16 models with their long-context state. Qwen3.5-4B has an index listing 9,319,737,856 bytes and no local safetensors shards. Gemma-4-E4B-it weights occupy about 15 GiB. Spark-X2.6-4B weights alone occupy 8,224,158,720 bytes. Its nine full layers alone add 9 x 32768 x 2 x 4 x 256 x 2 bytes at 32K. We included cached Qwen2.5-3B instead. The Round 2 dense and geometric runs used unquantized caches. Prefix tensors can be staged in host RAM between branches. Only GPU-resident attention calls enter timings.

## Exact diagnostic

All scores use the supplied rounded post-RoPE Q and K, scaled by 1/sqrt(d). FP64 recomputes every token score on the last dense query at each depth. Query heads sharing a KV head remain separate. A temporal block has 16 or 64 tokens. The semantic control approximately undoes RoPE on rounded keys with theta 1,000,000. It centers the middle keys per KV head, sorts by 16 seeded random hyperplane sign bits and preserves the first 64 and last 128 positions. It gathers original keys, values and scores together. Inversion affects only grouping. This measures one semantic ordering and cannot isolate the causal effect of RoPE.

Let Z be the full partition, p_b its normalized mass in block b and u_b a normalized upper bound. A drop set R must satisfy

    sum_R u_b <= epsilon (1 - sum_R p_b).
    Equivalently sum_R (u_b + epsilon p_b) <= epsilon.

The right side in the first inequality uses the exact retained partition. All blocks save one unit of work in this problem. Sorting eligible costs in ascending order and taking the longest affordable prefix maximizes cardinality. Any other set of k terms costs at least the first k terms. With u_b = p_b the exact criterion is cumulative mass <= epsilon/(1+epsilon). This identity explains heterogeneity for a fixed query, partition and masking policy. It gives no distribution-independent pruning percentage. The oracle knows all scores and cannot deliver free key skipping.

A ball uses the block mean and maximum Euclidean residual. Cauchy-Schwarz bounds every score. An axis-aligned box maximizes each coordinate independently, choosing the high endpoint for positive q and the low endpoint otherwise. This equals q dot midpoint + abs(q) dot halfwidth. A two-box block takes the maximum for gap screening and sums the two separate exponential envelopes for mass screening. All geometry in the FP64 diagnostic includes 1e-9 outward padding. The peak envelope charges B times the exponential of the true block maximum. The mass oracle sums the actual exponentials. Gap tests use the true global maximum and strict inequality. No fixed gap is interpreted as an aggregate budget.

For values let V_b be the maximum value norm in a block, V the global maximum, and y_A the retained normalized output. Then

    y - y_A = sum_{i in R} p_i (v_i - y_A)
    norm(y - y_A) <= sum_R p_b (V_b + V).

Omitting the second term misses renormalization. The weighted diagnostic replaces u_b by u_b (1 + V_b/V)/2, yielding a sufficient bound of 2 V epsilon on absolute output error. This is a different objective from a mass cap. A head with every value zero is trivial. The GPU uses outward-inflated positive norms. No relative error, model KL or next-token guarantee follows from this inequality.

### Reading the files

heads.csv has one row per model, length, layer, query head, ordering and block size. Columns suffixed h are individual drop counts. Suffix g intersects sibling drop sets, equivalent to the union of their retained blocks. Group counts repeat for each sibling. worst_g instead sorts the maximum normalized block cost across siblings, solving that stricter scalar problem exactly. Neither group rule claims the optimum of a general multidimensional knapsack. Tau numbers give the actual gap. Other suffix indices 0 through 4 map to 0.01, 0.005, 0.001, 0.0001 and 0.000001. V indicates the value objective. Default policies protect block zero and all blocks intersecting the last 128 positions. noBOS, noWin and free remove one or both restrictions. forced_no4_rel actually deletes tokens 0 to 3 and recomputes softmax. Slack is mean excess over the exact block maximum in scaled logit units. frontier_pct.csv averages counts as percentages of all blocks, protected blocks included. Scalar measurements retain their original units.

roles.csv independently recomputes the temporal B=16 mass frontier on CPU. matched and successors measure attention on earlier copies of the current token and on positions immediately following a copy outside protected blocks. They are proxies for retrieval and induction. A high pruning fraction alone cannot identify a head's function. Effective token count is inverse squared probability sum. Forced 80% removal discards the lightest eligible floor(0.8 M) blocks even when unsafe, solely as an ablation. Concentrated observations allow at least 80% at epsilon 0.01, diffuse observations less than 20%. Each observation refers to one query, with no claim of permanent head identity.

interventions.csv applies the same forced fraction at one layer and one head per branch. Batched final-token branches share the dense prefix excluding the final token and recompute their own current K and V through all subsequent layers. The unmodified row is the same batched BF16 model with FP32 attention. KL uses FP64 log probabilities. This estimates the effect of an intervention on one prediction. Rounding and the change of batch shape can move the mass frontier from the original replay. The role labels use the original FP64 oracle, while the intervention selects the lightest eligible blocks on its own current state. The oracle1_fp32 column refers to the FP32 attention calculation inside the BF16 branch.

interventions_fp32.csv repeats this with the BF16 model weights promoted to FP32 and the same shared BF16 prefix. The final query propagates in FP32. No extra information is recovered by promoting weights. joint.csv simultaneously forces the same removal fraction in 33 heads, the bottom or top tenth by the original oracle within that case. It reranks blocks on the branch at each layer. Each group contains the same number of heads. This contrast uses only six final queries and is sensitive to their content. It is an intervention outside the certified budget.

The standalone explorer.html displays the FP64 counts in heads.csv and is local to the deliverable. Cells are rounded to whole percentages. Focus, hover or click a cell for exact retained-policy differences. The semantic option changes grouping while preserving the attention task.

## Decode kernels

```python
from triton_aabb_csd_attn import Plan
plan = Plan(k, v, heads=q.shape[1], length=t, mode="mass", eps=.01)
out = plan.decode(q)
# Write k[:,:,t] and v[:,:,t] before appending.
next_out = plan.decode(next_q, length=t+1)
```

Use contiguous CUDA BF16 or FP16 tensors in [batch, heads, tokens, dimension] order on the current device, finite component magnitudes at most 65536, dimension 64 or 128, capacity up to 32768, query length one and at most 16 query heads per KV head. Plan owns mutable scratch including returned FP32 outputs. Use one stream and rebuild after non-tail edits. The caller supplies valid lengths with no holes. Existing KV and Q include RoPE. The supported epsilon interval is [0,0.01].

All modes refresh maximum K and V norms on the final 16-token block in O(16d) per KV head independent of context length. Box mode also refreshes both eight-token sub-boxes. The initial build is separate. The fused stages are separate GPU launches within one graph. The score kernel shares K among GQA siblings and fuses QK with block maxima and log partitions. It writes FP32 scores for the value pass. Thus mass, value and quota read every key. Their pruning counts refer to head-blocks omitted from the V reduction, not proportional savings in physical bytes. Box mode uses directional endpoints without reading old keys, plus exact scores from block zero and the most recent 128 tokens as partition witnesses. A dropped box skips both K and V in the final pass.

The selection kernel fuses costing, screening, compaction and certificate emission per query head. Let L lower-bound log Z. For exact scores use a reduction of guarded block log partitions. For boxes use the protected witness log sum. Define c_b as exp(upper log block partition - L), multiplied in value mode by (1 + V_b/V)/2. Mass and box drop only when the sum of c_b is at most epsilon/(1+epsilon), implying removed/retained mass <= epsilon. The value variant bounds absolute L2 by 2 V times the weighted sum. The device emits a padded absolute certificate. A bitonic sort finds the first unaffordable cost. All ties at that boundary stay. A final independent reduction checks spending. Mass, value and box route a head to the contiguous read loop when savings fall below 20%. This fixed cutoff is an implementation choice.

Quota uses an equal share of epsilon/(1+epsilon) per eligible block times the running full partition through the end of its 64-token tile. Each such prefix is at most Z. Summing proves the mass budget without sorting. This arm does not impose the 20% cutoff. Prefix sums are shifted by a common maximum in decode. The full corpus variant uses online rescaling and a prefix maximum key norm for the guard. In exact arithmetic both use the same quota rule. Floating reduction order, BF16 probability casts in the parallel variant and a final spending check in decode can yield different trajectories.

The value stage visits four retained blocks per tile, reads compacted indices or contiguous ranges, and accumulates the unnormalized vector, partition and maximum with online rescaling. Partial splits merge by multiplying numerator and denominator by exp(split maximum - global maximum) and summing before dividing. Empty splits contribute zero. Dense Triton is the earlier grouped tensor-core implementation with 64-token tiles and no index overhead. Its merge and the graph power meter, exit wrapper and cleanup helper are adapted from Round 1.

### Numerical scope

The inequalities above are exact in real arithmetic. For a dot product, absolute error is bounded in the standard FP32 reduction model by gamma_d times the sum of absolute products, at most gamma_d times the product of norms, with gamma_d = d u/(1 - d u), u = 2^-24. A directional endpoint vector may be longer than any single key. Its dot reduction uses the maximum key norm times sqrt(8) for an eight-token box, by bounding each selected coordinate square by the sum over eight keys. The implementation uses 5e-5 times (1 + scaled norm product), inflates block norms by 3e-5 plus 1e-12 and decreases log partition witnesses by a further 5e-6 times (1 + absolute pivot). Small tails are floored at exp(-70) in costing. The 0.998 budget factor provides reduction margin. These are engineering allowances for normal-range arithmetic. No formal implementation-independent bound on tensor-core reduction order, transcendental instructions or total floating output error is claimed.

The independent FP64 device audit uses original tensors, checks upper and partition inequalities without a score tolerance, validates protected indices, tail ratios or weighted error, recomputes normalized restricted attention and checks its analytical error. A 1e-11 (1+V) allowance applies to the FP64 output comparison. Kernel roundoff is measured separately against that restricted reference, with an empirical limit 0.0002 (1+V). Audit counts include repeated inputs across policies. They cover all timed sparse final-query layers, controls and append tests. They do not cover every corpus token. A pass is evidence on these inputs, not a proof of bit-exact GPU softmax.

## Fidelity and timing

All model inputs are offline Qwen2.5 base checkpoints in BF16. The WikiText-2 raw test strings are joined by newlines and prefixed by one model BOS. The full test uses disjoint sets of 4096 next-token targets with the previous ground-truth token as the next segment's first input. Context resets at each segment. Every target including the last short segment is counted once. The parallel kernel implements causal quota masking at every layer, with no sampling or sparse speed claim for this path. It computes dense tiles and masks probabilities before the value product. The zero-budget row isolates arithmetic changes. Segment-level sums provide independent weighting checks.

The long-context trajectories use dense causal prefill followed by 32 consecutive teacher-forced next-token predictions per length. Each branch updates its own KV at every layer. These are samples, not full-corpus PPL at four lengths. tau18 uses guarded FP32 true block maxima and a dense masked softmax as a diagnostic. Relative L2 and cosine compare attention vectors across heads to BF16 SDPA on each branch's own inputs, averaged over layer-token pairs. Max absolute logit difference, KL(dense || branch) in nats, top-1 agreement and PPL use full model trajectories. Corpus log probabilities use FP32, with FP64 aggregation of chunk statistics. Single-token metrics use FP64 log probabilities. A mass budget does not bound the logit changes.

Timing uses one warmed CUDA graph per arm for the dense trajectory's final query through all layers in order. Only attention is replayed. The PyTorch fused selector must report FLASH_ATTENTION. All arms include host launch and amortized stream synchronization. Sparse calls include last-block refresh, scoring or box evaluation, compaction, value computation and merge. Projection, writes of the new KV token, prefill, initial index construction, compilation, graph capture and audit are outside timing. No extrapolation to end-to-end generation. Graphs use fixed inputs and may benefit from cache reuse.

Each arm has at least 0.65 s warmup and a 1.3 s or longer timed interval, with rotated order. NVML is polled at nominal 100 Hz. timing.json contains relative timestamps and watts. Linear interpolation and trapezoid integration give gross GPU board joules per layer-step. This is not wall power. Sensor updates can lag polling, and clocks, temperature, fans and host load are uncontrolled. A single interval per arm cannot resolve small ratios. Flash and dense speedups use baseline time divided by candidate time.

Controls place a known strong key with a unit value marker far from the window, a weaker decoy and either neutral or opposing keys in the rest of its block. Success requires true maximum, retention and output marker above 0.99. Trials repeat across modes and share KV within groups. These are synthetic retrieval probes at model shapes, not language-model question answering. The seeded isotropic Gaussian null checks observed drops and budget violations. No universal zero-drop property for random inputs is assumed.

## Full test receipts

The 15 rows in corpus.csv reduce the three segments-*.json files. Each model and budget has 72 full segments plus 4,027 final targets, for 298,939 predictions. Use total drops divided by total causal head-blocks. Weight KL and agreement by targets, and exponentiate the mean negative log likelihood before subtracting dense PPL. Resetting context limits comparisons to this segmentation. The corpus measures fidelity with quota masking. It does not measure the speed or fidelity of HQK.

The original 3B corpus log ends with zero allocated bytes. Its exit-trap reading is missing from that file. The reported post-exit reading was 2 MiB and a separate query at sealing also returned 2 MiB. hygiene.json labels the latter separately. To aggregate existing receipts without launching any CUDA workloads, run report.py and then explore.py with the interpreter above. The report checks memory through nvidia-smi.

## HQK replay experiment

Run from this directory on CPU with the twelve saved tensors present. Requires Linux fork, a C++17 compiler, NumPy, PyTorch and pandas. The temporary library is built outside the deliverable. The run uses eight CPU workers. No network access or GPU allocation is needed.

```bash
set -euo pipefail
p="$HOME/.venvs/aletheia-gpu/bin/python3"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$p" -I -B hqk_baselines.py
"$p" -I -B hqk.py
# Validate with the supplied timing receipts, or regenerate those as described below.
"$p" -I -B hqk_verify.py
"$p" -I -B explore.py
```

Each replay supplies one post-RoPE final dense query per layer and head. There are two KV heads and respectively 7, 6 or 8 siblings per KV head. Use contiguous 16-token blocks, first block and final 128 tokens protected. All pruning percentages include the protected blocks. hqk_inputs.json hashes the serialized inputs. The verifier also matches tensor bytes on the original six cases to geometry.json. hqk_baselines.csv repeats ball, AABB (box), two-box (half), true-peak and mass diagnostics using the exact retained denominator on all twelve inputs. The value-weighted device results in timing.csv use a different budget.

### Representation and bounds

Generate the Sylvester matrix S of order 64 and independently draw 128 signs via NumPy default_rng(6401), splitting them between chunks. For row vectors multiply each chunk by D S / 8. The same signs apply to every query and key. Since S Sᵀ = 64 I and D² = I, the block diagonal transform preserves inner products. hqk_reference.csv reports the maximum measured score drift, plus mean within-token Pearson kurtosis (fourth central moment divided by squared variance) and max absolute component over RMS. These average each KV token once per replay. One sign draw gives paired measurements, with no distributional guarantee of improvement.

For each token compare one scale over d against one per 64 coordinates, identical at d=64. Symmetric uses integer range ±(2^(b−1)−1), with scale equal to absolute maximum divided by the positive endpoint. This uses three levels at two bits. Affine uses minimum plus scale times a code in [0, 2^b−1], scaling by the range divided by 2^b−1. Round to nearest even and clip. A constant affine group uses code and scale zero. Integer codes use an int8 container in the simulator. The decoded representative is the actual binary64 result. Cache the measured residual norm per token at encoding, with no fitted radius or quantization-noise model. Each variant needs only its own statistics. The simulation materializes the decoded array for vectorization and keeps statistics in RAM for the active KV head. It does not save a second KV cache on disk.

For transformed query a, decoded key c and residual e, center at a·c. CS adds ||a||₂ ||e||₂. Holder adds ||a||₁ ||e||∞. Sub8 adds the sum of ||a_j||₂ ||e_j||₂ over disjoint orthogonal eight-coordinate spans. Each term bounds the corresponding absolute dot error. Divide center and radius by sqrt(d) and pad outward, giving both U and L. Every block peak is bounded by max U. Charge the tighter sum of exp(U) per block, avoiding the additional looseness of 16 exp(max U). Slack in hqk.csv is the mean of max U minus the original unrotated FP64 peak over all head-blocks.

### Selecting without full keys for dropped blocks

The C++ selector receives upper scores, the full query, a common offset and access to the key store. The 3B run uses zero offset. Its completed rows were retained when the shifted path was added for the other models. Some 1.5B scores exceed 11,000. For 0.5B and 1.5B subtract the protected maximum from every score before exponentiation. This shift needs only committed keys. For these two models the independent audit uses a separate dense-maximum shift, compares spends in log space and rescales the witness. The diagnostic baselines always shift by the dense maximum. In that gauge any term above exp(40) already exceeds the budget and can be assigned infinite cost. It has no V, dense scores or true partition. Sort eligible blocks by increasing upper mass. Start with the protected blocks retained. Evaluate their full-key scores to initialize a running lower bound Zlow on the retained partition. Until the remaining prefix costs at most ε Zlow, commit its most expensive block to retention and only then load that block's keys and add its lower partition. The nested sweep snapshots each budget before continuing to the stricter one. At a given budget no full key in its dropped set was needed. This is a per-query logical access count. A sibling can still need those keys. Shared pruning counts only the intersection of all sibling drops.

For the resulting mask, true removed mass ≤ upper cost ≤ ε Zlow ≤ ε Zkept. This also bounds the fraction of the full partition by ε/(1+ε). The method finds the longest affordable prefix in this order, with conservative rounding. It does not solve an oracle optimization over arbitrary masks. The Python audit separately reads all original keys and checks both endpoints on every token, each block maximum, protected membership, the lower partition, the upper spend, and the exact removed/retained ratio for all three masks. Distinct totals count token and block checks once per bound variant, and budget checks once per variant and ε. The synthetic FP64 calculations use standard normal draws at 8K for eight KV groups per model shape. The adversarial control replaces coordinate zero with a remote 32-logit needle surrounded by −6 distractors and a separate 16-logit decoy in that coordinate. A hit requires a true maximum, dense probability over 0.99 and retention. Controls reuse draws across variants. The sorted rule can safely drop some Gaussian blocks. Count a false drop if the certificate or the exact budget fails, and separately report the actual number dropped. For equal quotas, hqk_verify.py regenerates the same Gaussian inputs and checks that even the lightest eligible block exceeds its allowance under the exact protected witness. This is an independent CPU check of that policy. The GPU timings and audits cover real replays only.

### Floating point envelope

The certificate targets real arithmetic on the supplied rounded tensors under ordinary binary64 round-to-nearest, with no fast math. The following conservative guard is specific to these dimensions and norm limits. The query norm is below 256 (also independently checked for every real query), key norm below 1024 and decoded norm below 4096. Synthetic queries use the same limits. A value outside the supported domain fails verification. Residual norms are computed from actual decoded coordinates in FP64. The score guard covers their rounding as well as transform and arithmetic error.

* Write u = 2^−53 and γₙ = nu/(1−nu). Each transformed vector has 2-norm error at most 8 γ₁₂₈ times its norm since the absolute transform has operator norm 8. Thus scaled inner-product drift from both transforms is below 8e−9. The exponent range of BF16 inputs and these operations keeps nonzero squares in binary64 range.
* The absolute product sum for the decoded dot after scaling is below 132,000. The Euclidean or subspace radius is below 165,000 by Cauchy-Schwarz. The Holder radius is below 264,000 since nearest-grid error in each coordinate is at most half a step, below 1025 even for the coarsest grid. These caps include headroom for rounding. In a norm, square and sum use at most 129 rounded operations along any path, plus residual subtraction, square root and final products. Even allowing γ₅₁₂ on the combined absolute magnitudes covers both computed norms, the 16-term subspace reduction, the dot, addition and scaling. This adds less than 2.3e−8. The outward 1e−7 logit pad covers these errors, final rounding and the smaller direct unrotated witness dot error. No tolerance is subtracted in the audit.
* To avoid depending on a library exp error guarantee, the selector evaluates the degree-12 exponential Taylor polynomial at x/4096 by nested multiplication, then squares 12 times. For |x| ≤ 600 the reduced argument is below 0.147 in magnitude. The relative truncation error is below exp(0.294) 0.147^13 / 13!, and rounding before squaring is bounded by γ₃₆ exp(0.294). Propagating through 4096 powers and at most 4095 additional rounding factors gives relative error below 3e−11. Positive block and prefix sums add at most γ₂₀₆₄. Larger arguments give infinite upper cost or a lower contribution capped at exp(600). Smaller ones give an upper contribution floored at exp(−600) or zero lower contribution. The selector inflates the upper spend by 1e−9 and deflates the lower sum by 1e−9. It tests against a further reduced right side to cover the final comparison and decimal budget conversion.
* hqk_bandwidth.csv models an ideally packed screen plus separate full BF16 K and V for retained blocks. For metadata m bits per coordinate, code width b, pruning fraction p, total bits per coordinate are b + m + 32(1−p). At fixed measured p the break-even width b* = 32p − m. Each scale, affine minimum and residual statistic costs 64 bits here. The metadata-free limit is 32p. The per-head model assumes independent reads. The shared model assumes perfect reuse across siblings and a single fetch of every needed KV block. Both omit sorting, intermediate buffers, alignment, cache effects, index construction and indirect access. A nonpositive b* precludes a positive code width in that model. These are traffic estimates only.

### Packed Triton replay

The CPU gate requires at least 30% per-head pruning on 3B at 32K. To repeat the GPU comparison use `./hqk_gpu.sh` from this directory, then rerun hqk_verify.py. The wrapper uses the host resource guard with a 10 GiB minimum, idle GPU and 300-second timeout. It requires zero live CUDA bytes and less than 50 MiB after exit. The benchmark resumes completed cases in ../replays/hqk-both-*.json. Run with fresh timing destinations to remeasure. The CPU sweep was paused for GPU timing.

Both variants use the same HD signs, affine 4-bit groups of 64 and eight-coordinate residual norms. Pack two codes per byte, one from each group. Each token also stores 16 residual norms, two scales, two minima and a key norm in FP32. That is 64 code bytes plus 84 metadata bytes, or 9.25 bits per dimension. The GPU metadata cost is 5.25 bits per dimension. The separate FP64 simulation has different costs. Metadata construction is a one-time operation outside timing on static replay tensors. Both arms time query rotation, the protected full-key witness, packed screening, all selected BF16 K and V reads, accumulation, diagnostic stores and the final merge. Neither arm measures append or projection.

* **hqk** uses a single fused screen and attention loop per split. It unpacks each block, evaluates the sum of token upper exponentials in log space and branches around full K and V loads when its upper cost fits 0.0099 times the protected lower partition divided by the number of eligible blocks. The protected witness alone can be very weak. Split partials merge through a common maximum.
* **sorted** separates screening from accumulation to share a budget across blocks. Take the largest estimated block cost in each of 32 residue classes of eligible block indices modulo 32. Commit these blocks and recompute their full-key contributions to strengthen the protected lower partition. Sort the remaining costs, admit the strict prefix below the first cost that exceeds the cumulative budget, recheck spending, compact indices, gather retained K and V and merge splits. Committed witnesses are read again during accumulation. The CPU diagnostic uses a richer running partition than either GPU schedule.
* The cached residual radii use FP64 reconstruction from stored scale and minimum, then inflate by 1.00001 plus 1e−10 before FP32 storage. FP32 screening adds 0.0001 times one plus the scaled product of query and key norms. The full-key witnesses use downward guards. GPU bounds are empirically checked on these replays. The CPU binary64 proof does not apply to GPU instructions. For every layer, hqk_bench.py checks peak and log-cost enclosures, protected and extra witness partitions, aggregate spend, exact removed/retained ratio, analytical truncation and numerical output against independently restricted FP64 attention. The sorted path also checks index reconstruction.
* The main four-arm receipts are hqk_timing.json and hqk_timing.csv. The earlier three-arm run is retained in hqk_quota_first.json and hqk_quota_first.csv. One warmed CUDA graph interval per arm, at least 0.65 seconds warmup and 1.5 seconds measurement. The arm order rotates by case. Timings average over layers, including host launch and completion. Flash uses PyTorch SDPA with GQA and the Flash backend check. Dense uses the grouped Triton implementation. Gross GPU board energy comes from NVML interpolation at interval boundaries and trapezoid integration, with no idle subtraction. Wall energy, display, host consumption and whole-model decode are outside this comparison. The laptop was uncontrolled and small differences should not be interpreted as stable gains.

### Paired summary across all twelve replays

Give each model and length combination one vote after averaging its head-blocks. For affine 64-coordinate groups and the eight-coordinate subspace bound, the following values compare the original basis to the signed Hadamard basis at ε=0.01.

|Bits|Raw slack|Rotated slack|Raw pruned %|Rotated pruned %|Rotated shared %|
|---|---:|---:|---:|---:|---:|
|2|75.37454|44.73308|0.01812|0.01069|0.00055|
|3|29.71560|19.89841|3.69538|4.67220|0.36564|
|4|12.34125|9.03617|22.19827|25.06483|5.05899|

The same averaging gives key kurtosis 9.50486 before and 2.82486 after rotation, and peak/RMS 4.67174 before and 2.66147 after. The largest observed scaled dot-product drift was 1.14e−13. At two bits the mean slack decreased while mean pruning fell slightly. A lower average peak bound need not reduce the cost of the cheapest blocks. The 32K mass oracles here use the strict mass objective. The previously reported 74.39% to 79.29% range is for the value-weighted GPU path.

For the 3B 32K CPU winner the metadata-free break-even width is 10.314019 bits per coordinate per head and 3.025391 with sibling reuse. Its FP64 metadata consumes 10 bits per coordinate. For the actual sorted GPU layout, even idealized shared traffic including packed data is 1.20390 times the dense KV bytes. hqk_gpu_bandwidth.csv gives both GPU schedules for each timed case. No hardware memory-transaction counters were used.
