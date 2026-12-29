# Calibrated observer, Zorn LUT4, rank training and exact graph execution

**29 December 2026 · CPU development and offline SM_86 preparation · live device verdict pending**

> Development report written before the live GPU run and preserved as the pre-run record. The live run has since completed on an RTX 3080 Laptop GPU with overall verdict KILL (2/6 gates PASS: KG-2 and KG-4). See README.md for the live results, gpu/STAGE1_VERDICT.json for the sealed verdict, and RENAMING.md for the published file names.

## Decision

**Keep signed quaternion transport in FP32.** In the seed-811 CPU experiment, quantizing only the learned transport reduced 2T accuracy at length 1024 from 576/576 to **165/576**, even with zero change in the observed Riccati posterior and gain. Quantizing FFN and output weights retained **576/576**. In the separate seed-2303 byte experiment, that mixed placement retained **0.0000 bpb positive drift** at a cost of **0.00927 bpb** at 1024. These observations motivated the fixed deployment candidate. They do not prove a general accuracy or speed guarantee.

**The exact executor explains the strict accuracy gain.** It got 280/280 independent-oracle answers and 0/280 with the targets exchanged between matched twins. In a further CPU pilot after sealing, every strictly verified arm tied. At 35 calls per 70 requests, mixed observer routing scored 200/280 versus 198/280 for RoPE and 210/280 for diagonal. The observer had no consistent advantage over RoPE across lengths. This is adverse evidence for KG-6. The live comparison, including energy, remains open.

**All six live gates are unmeasured.** This directory was built with `CUDA_VISIBLE_DEVICES=""`. No GPU execution, NVML query, Lean build or dataset download was used. [PREREG.md](PREREG.md) fixes the workloads, eligibility criteria and verdicts. [GRAPH_PROTOCOL.md](GRAPH_PROTOCOL.md) specifies the exact semantics. The launch block at the end is for the assigned live slot only.

## 1. Evidence carried forward

I checked both neighboring `PREREG_SHA256SUMS` manifests against their files, and their digests against the saved device JSON. Historical extract (historical.json) records the SHA-256 hashes of both original receipts and the measurements used here. The surrounding reports predate the device receipts. Where numbers differ I use the saved receipt.

| Earlier experiment | Verified scope and result |
| --- | --- |
| Companion observer study (kalman-csp1-so3-adjoint, in this repository) | Five live gates passed, 83.0445 s, 345,579,520 peak allocated bytes, 3,095 samples, zero exit allocation. All three ADJ seeds have D=0 and 576/576 at both 2T lengths, with 24/576 crossed. At 1024 the three byte improvements span 0.1731–0.2058 against diagonal and 0.2600–0.2866 against open loop. |
| Companion observer study speed | At 2048, batch eight, forward + cross-entropy + backward, observer/RoPE = 3.6881× tok/s and 4.4759× tok/J. Observer window 1,900,202 tok/s and 29,346.5 tok/J. The 20,644.4 tok/J figure describes the whole heterogeneous suite. |
| Companion Zorn LUT4 study (prior experiment, receipts retained by the author) | Overall KILL for the registered Z21 hypothesis. Direct packed Zorn beat expanded dense on all 21 pairs in each small-M cell. M=1 depth one 1.6644×, depth eight 2.1395×, M=16 depth one 1.3081×. Z21 lost at 0.9744× and 0.8518× against its stronger comparison. |
| Companion Zorn study auxiliary results | Saved M=1024 training medians were 3967.89 μs rank and 4574.66 μs free, about 1.153×. At 2048 the saved earlier affine scan medians were 343.65 μs against 10832.08 μs doubling, about 31.52×. The supplied 3955.6/4561.9 and 325.6/10818.6 μs values differ slightly. This affine scan comparison does not time the full Riccati observer. |

The 4096-square decode comparison uses a weight queue. Its denominator and operations differ from those in the companion observer study. Multiplying 3.6881 by 2.1395 would give a number without an observed common workload. This study measures the common workload directly.

## 2. Executable architecture

| Stage | Implementation and boundary |
| --- | --- |
| Training | [training.py](training.py), [quality.py](quality.py). AdamW, cosine decay, gradient clipping, matched windows and ordered-word curriculum as in the companion observer study. In the auxiliary structured arm, FFN and vocabulary maps use the 21-term batched training factorization with FP32 masters. |
| Pack once | [braid.py](braid.py), [projections.py](projections.py). Freeze copies of the same checkpoint. Encode either native tied weights or a free dense matrix through the Zorn right unit. Apply the signed block transform, fit LUT4 codes and FP16 scales, materialize the effective matrix for prefill. |
| Prefill | [scan.py](scan.py) keeps the final unprojected mean and covariance. On CUDA it launches the same variance and mean kernels as in the companion observer study. RoPE retains K/V and angles. Diagonal retains its final hidden vector. |
| Cached token | A dedicated one-warp-per-row Triton step normalizes transports, maps rates, updates the observer, emits the adjoint and optional diagnostics. For M=1 or 16 packed maps rotate the activation and use the fused direct 32-product Zorn kernel. Other row counts use the cached reconstructed FP32 weight. Kernel selection fixes `DIRECT=True` at compile time. No rank transforms occur in this packed step. |
| Exact requests | [routing.py](routing.py) consumes only public prefixes and model outputs. [graph.py](graph.py) performs typed execution on selected requests. [graph_trial.py](graph_trial.py) controls training, independent scoring, abstentions and matched call counts. The auxiliary rank-trained graph arm is converted before running this same path. |
| Measurement | [performance.py](performance.py), [micro.py](micro.py), [runtime.py](runtime.py), [verdict.py](verdict.py). Pair latencies by round. Integrate independent UUID-bound power windows. Recompute results from saved counts, signals, timings and samples. |

The original `models.py`, controls, data reader, groups, exact oracles, two scan sources and two original verifiers are byte-identical snapshots. The companion Zorn study's `triton_z21_block_gemm.py`, `z21_octonion_linear.py` and the scheme JSON are byte-identical too. The new modules choose the direct branch. The reference source retains the losing branch for algebra checks. The three parquet files are not committed; their SHA-256 hashes are pinned in `data.py` and in `PREREG_SHA256SUMS`. Supply the pinned WikiText-2 snapshot under `data/` to reproduce the live run.

### Model budgets and matching

| Backbone | Byte / graph trainables | 2T trainables | B=1 cached tensors at L=4096 |
| --- | ---: | ---: | ---: |
| Control_RoPE_Transformer | 139,584 | 139,712 | 4,526,080 B |
| Control_DiagLinearSSM | 139,584 | 139,712 | 512 B |
| Control_Kalman_CSp1_Only, original ADJ | 139,680 | 139,712 | 640 B |
| Open-loop CSp(1) | 139,744 | outside live grid | outside live grid |
| Native rank FFN / output | 66,592 | outside live grid | 640 B |

Matched byte arms have two blocks of width 64. ADJ has 16 quaternion heads, a 240-output input projection per block, and SwiGLU width 175. RoPE has four 16-channel heads and SwiGLU width 192. ADJ has no QKV. Its transport, observation, probe and rate bundle is the corresponding input projection. The all-quantized RoPE arm covers QKV explicitly. In the mixed ADJ arm only FFN up/down and the final vocabulary or classifier are packed. The post-scan mixer, state projections, norms, embedding and state arithmetic stay FP32. Frozen derivatives of matched checkpoints retain identical training budgets. The smaller native rank arm tests width-fixed tying separately.

The recurrent cache stores \(2\times16\times(4+1)\) FP32 scalars per sequence, independent of L. The two RoPE layers and shared angles store \((1024B+64)(L+64)\) bytes at prefill with batch B, including 64 reserved continuation slots. A step writes the next unused position. Branches need separate continuation caches. These numbers exclude weights, input buffers, transient activations and Python objects. Sequence prefill, graph parsing and memory traffic still cost work that grows with L.

## 3. Observer algebra and precision boundary

### Theorem 1. Positive projective and quaternion scans

Let \(u_t\) be a scalar-first unit quaternion, \(z_t\) an aligned observation, \(Q_t,R_t>0\), \(0<\rho_t\le1\), \(m_0=0\), \(P_0=0\). Write \(f=\rho^2,\ v=fP_{t-1}+Q,\ d=v+R,\ \beta=v/d,\ k=R/d\), with time subscripts suppressed. The updates are
\[
P_t=R\beta,\qquad
m_t=k\rho\, u_t\otimes m_{t-1}+\beta z_t,\qquad
M_t=\begin{pmatrix}Rf&RQ\\f&Q+R\end{pmatrix}.
\]
Then \(P_t=(M_t\cdots M_1)_{01}/(M_t\cdots M_1)_{11}\). Acting on \((P,1)^T\) yields the fractional update directly. The determinant \(fR^2\) is positive. A common positive rescaling cancels in the ratio. Later transforms multiply on the left. After the scalar prefix scan set \(A=k\rho u,\ b=\beta z\). Since Hamilton multiplication is associative, later-after-earlier composition
\[
(A_2,b_2)\circ(A_1,b_1)=(A_2\otimes A_1,\ A_2\otimes b_1+b_2)
\]
is associative. This proves the two scans recover the sequential observer in real arithmetic. Zorn weights never participate in the temporal product.

On bytes, the learned rate logits \(a,b,c\) give \(\rho=.05+.95\sigma(a),\ Q=.01+\sigma(b),\ R=.01+\sigma(c)\). On words \(\rho=1-.0002\sigma(a)\). The first letter uses \(Q=.5+\sigma(b), R=(1+\sigma(c))2^{-12}\). Subsequent letters use \(Q=(1+\sigma(b))2^{-20}, R=2+4\sigma(c)\). A zero raw quaternion defaults to the identity.

**Range.** For \(2^{-5}\le\rho\le1,\ 2^{-20}\le Q,R\le2^{10}\), vertical top/bottom ratios lie in \([2^{-21},2^{10}]\) and horizontal left/right ratios in \([2^{-21},2^{20}]\). A positive product inherits the vertical bounds from the left matrix and the horizontal bounds from the right, since each ratio is a weighted average. After scaling by \(2^{-\lfloor\log_2(\max M)\rfloor}\), the maximum lies in \([1,2)\) and the minimum is at least \(2^{-42}\) in real arithmetic. This explains the FP32 exponent normalization. It does not prevent loss of a very small determinant or decay of long affine products. No inverse prefix is needed. Retention uses \(R/d\) directly.

**Kernel mechanics.** The 128-lane tile scan, summary spine and carry application cover lengths up to 16,384. Short inputs fit one pass per scan. The reverse pass propagates the quaternion adjoint with the conjugate of the next coefficient. For mean cotangent \(\lambda_t\) and direct gain cotangent \(g_t^\beta\), define \(B_t=g_t^\beta+\langle\lambda_t,z_t-\rho_t u_t\otimes m_{t-1}\rangle\). Since \(\partial P_t/\partial v=k_t^2\) and \(\partial\beta_t/\partial v=k_t/d_t\), the reverse covariance recurrence is
\[
G_t=g_t^P+f_{t+1}\left(k_{t+1}^2G_{t+1}+k_{t+1}B_{t+1}/d_{t+1}\right).
\]
The code handles direct cotangents of all three outputs. FP64 autograd, analytic VJP and a sequential dense-matrix recurrence independently check this derivative.

### Theorem 2. The quotient and signed tasks have different readouts

The byte readout is \(m\otimes V\otimes\bar m/(\|m\|^2+10^{-6})\). Changing both occurrences of \(m\) to \(-m\) leaves it unchanged. On imaginary probes this is an SO(3) action attenuated by \(\|m\|^2/(\|m\|^2+10^{-6})\) for nonzero \(m\). The same sign invariance collapses 24 binary tetrahedral lifts to 12 rotations. No classifier of this quotient alone can distinguish both central signs on a balanced lift pair. The inherited 2T model therefore uses \(m\otimes\overline{\mathrm{unit}(\mathrm{frame})}\) with learned right frame. The input letters are right factors. Conjugating reverses multiplication order, explaining the prior for the trainable left transport. The learned model never receives a product table. This distinction is essential to the zero-regression test.

### Theorem 3. Covariance stability and transport error are separable

For fixed \(f,Q,R\) and any \(p,p'\ge0\), direct subtraction gives
\[
 F(p)-F(p')=\frac{fR^2(p-p')}{(fp+Q+R)(fp'+Q+R)} .
\]
Thus \(0<F(p)<R\) and the map contracts by at most \(f(R/(Q+R))^2<1\). With identical rate sequences and initialization, induction gives identical P and gain for every transport, including a completely wrong one. The partial derivatives with respect to \(Q,R,f\) are \(k^2,\beta^2,p k^2\) respectively. Those formulas give a local error budget when a quantizer also changes the rate rows.

A counterexample uses two steps with \(\rho=Q=R=1,\ z_1=1,\ z_2=0\). The common posteriors are \(1/2,3/5\). Choosing \(u_2=1\) or \(-1\) gives opposite means \(1/5,-1/5\). Even innovation *norms* coincide here. For two trajectories, with tildes for approximations,
\[
\|\tilde m_t-m_t\|\le\|\tilde A_t\|\|\tilde m_{t-1}-m_{t-1}\|
+\|\tilde A_t-A_t\|\|m_{t-1}\|+\|\tilde b_t-b_t\|.
\]
This follows by adding and subtracting \(\tilde A_t m_{t-1}\) and using the quaternion norm identity. Unit transports close to full retention can accumulate angular errors over many steps. The inequality does not show that every LUT4 transport will fail.

**Exact placement criterion.** At fixed input bytes, changing only a final classifier cannot change any earlier mean, covariance or gain. A first-layer FFN applied after the first observer cannot change that observer. It can change every downstream observer via the residual stream. A word FFN feeds the observation bundle and has no covariance-invariance theorem. If the top logit gap is \(\gamma>0\), the winning class is preserved when the maximum absolute logit perturbation is below \(\gamma/2\), by bounding the change of every pairwise gap. This sufficient condition is per example. In free generation, changed tokens can change later states even for classifier-only quantization. Hence the live test uses identical targets as well as greedy runs.

### Theorem 4. Exact structured conversion before the LUT

Let \(B_c=L(e_c)\) be the matrix of left Zorn multiplication by basis vector \(c\) in the inherited interleaved coordinates. The direct expansion has four disjoint signed entries per basis matrix. Therefore \(\langle B_c,B_d\rangle_F=4\delta_{cd}\). On full blocks the least-squares projection of free \(D\) has coefficients \(\langle D,B_c\rangle_F/4\). On a cropped block divide by the surviving occurrence count, setting unobservable coefficients to zero. Orthogonality proves optimality and shows why imposing the tie after free training would usually be lossy.

The 21-term scheme satisfies \(T_{oab}=\sum_{r=1}^{21}W_{or}U_{ar}V_{br}\) on every one of the 512 basis coefficients. Bilinearity extends this equality to all real operands and differentiation gives identical exact VJPs. The rank training path transforms both sides, performs 21 batched products, and recombines. Direct decoding uses the same eight trained coefficients per full block. This equality is algebraic. The transformed FP16 GEMMs can round differently from FP32 dense expansion.

For a free map, put eight consecutive output coefficients for column \(i\) into an octet \(w_i\), and lift \(x_i\) to \(x_i(1,1,0,0,0,0,0,0)\). This Zorn right unit gives \(w_i x_i\) coordinatewise. Summing recovers the arbitrary matrix before quantization, paid for with an 8× activation expansion before padding. This control isolates LUT error from projection error.

Within each group of 64 octets use \(S=(H_{64}/8)\operatorname{diag}(s)\) on both coefficient and activation streams. \(H^TH=64I\) implies \(\sum_i (Sw)_i\star(Sx)_i=\sum_i w_i\star x_i\) by bilinearity and \(S^TS=I\). The non-associative Zorn product needs no rebracketing. Set codes by midpoint bins on RMS-normalized components. For fixed code values \(c\), the least-squares scale is \(\langle c,w'\rangle/\|c\|^2\), rounded to half. Decode low-even/high-odd nibbles and round the scaled LUT values to half. Apply \(S^T\) and crop to obtain the effective prefill weights. With complete tied blocks the squared matrix residual is exactly four times the squared coefficient residual. Cropping or the scalar lift requires the actual effective matrix residual. The code computes that full residual on every conversion, separately from activation rounding.

For \(J=\lceil N/8\rceil\), native \(I=64\lceil K/512\rceil\) or lifted \(I=64\lceil K/64\rceil\), the projection wire costs \(4JI+16J(I/64)+I+32\) bytes before bias. The deployed prefill cache adds \(4NK\) bytes. In the CPU pilots the five MIX maps used 46,432 wire bytes and the native rank variant used 37,472, each with 334,336 bytes of effective FP32 matrices. This implementation reduces packed weight traffic on decode but keeps that extra resident prefill copy. No whole-model VRAM savings are inferred.

## 4. Exact execution and the leakage claim

The public interface is a byte sequence beginning `G40!`, followed by four-byte records in four typed banks and a final four-byte query. It has 32 vertices or keys per bank and two 12-digit operands. The prediction is one byte. The seven query families are multi-hop reachability, shortest distance, anchored directed cycle, parity of a shortest path, write order, a requested digit of the exact sum including possible carry-out, and current entity binding. The arithmetic executor computes all 13 result positions. It is not an unrestricted symbolic language. Directions, banks, last-write semantics, carry chains and distractors are specified in [GRAPH_PROTOCOL.md](GRAPH_PROTOCOL.md).

**Exactness.** Record induction preserves precisely the edge union, register contents, write order and decimal positions. BFS checks a return edge before rejecting a visited vertex, which makes a positive cycle distinguishable from an empty path. The queue processes vertices in increasing distance. For decimal column \(i\), write \(d_i+10c_{i+1}=a_i+b_i+c_i\). Multiplication by \(10^i\) and summation cancels all intermediate carries and proves exact addition. Parsing costs \(O(L)\), BFS \(O(V+E)\) and addition \(O(D)\). The bounded banks are fresh on each request. Timestamps take \(O(\log L)\) bits. Parsing the prefix is included on each real request.

**Noninterference theorem and limits.** Fix parameters, ordered public prefixes, compiled code and the independently frozen calibration threshold. Replacing evaluator labels, task metadata or future bytes outside the prefix cannot change the inference output. The input tensor is obtained solely from prefix bytes. Causal layers depend on these tensors, the prior cache and fixed parameters. The online threshold consumes only a terminal statistic. The executor accepts a single immutable `bytes` argument and uses fresh local state. The strict correction branch also depends only on the proposal and the executor result. Composition establishes the claim by induction. Quota ordering additionally depends on other public requests and their fixed order, so it is labeled as a separate batch comparison. Training legitimately uses supervised labels.

The generator scores programs **before serialization** using edge relaxation, reverse assignment tracing and integer powers of ten. Its encoder never supplies a class index or a solved graph to the model. Counterfactual twins have identical histograms and identical final 75% of bytes, with distinct correct answers. Any deterministic function of just those shared features is correct on at most one per pair. The balanced support varies by task. The suite checks split disjointness, swapped labels, malformed requests, future byte perturbations, reverse gradient leakage, planted order/sign/matrix/peek faults, executor resets and unframed pass-through. A proof of this data flow cannot exclude every statistical shortcut in a constructed distribution or prove general reasoning. The hand-coded executor itself is extra capability. Its benefit must be credited separately.

### Native routing and fair ablation

For final-token head \(h\) define
\[
 e_h=z_h-\rho_hu_h\otimes m_{h,\mathrm{prev}},\qquad
 s=\frac1{16}\sum_h\frac{\|e_h\|^2}{\rho_h^2 P_{h,\mathrm{prev}}+Q_h+R_h}.
\]
The step emits this score along with head-mean posterior \(P\) and gain. This is the normalized innovation squared of the actual update. No fitted classifier is added. The variance channels are learned. The Kalman formula alone supplies no guarantee that a high score predicts a wrong byte. In particular, the signed counterexample above refutes certification by covariance alone.

| Comparison | Question answered |
| --- | --- |
| Plain RoPE, diagonal, `Control_Kalman_CSp1_Only` | What can each neural model predict without symbols? |
| `Control_RoPE_Plus_GraphSidecar`, ADJ plus sidecar, MIX plus sidecar | What changes when the same exact executor serves different backbones? |
| Strict mode | High-risk proposals abstain. Low-risk proposals are verified and corrected. All framed requests call the executor. Any accuracy advantage here would signal a defect. |
| Selective online mode | A score at least the unlabeled median triggers an exact request. Otherwise commit the neural byte. Count calls, corrected errors and errors left unverified. Plain and selective scores reuse the same neural predictions. |
| Fixed half quota | Compare high innovation to RoPE entropy, same-model entropy, posterior-only, reversed order and seeded random selection. This separates routing effectiveness from purchasing more exact calls. |
| `Control_Destructive_Interference_Check` | Matched head, FFN/output, gate, full and isolated transport interventions. Keep all failures visible even if MIX passes. |
| Native rank → LUT4 plus graph | Test all components together after training tied projections. Its smaller parameter count keeps it outside the matched primary comparison. |

For a set \(S\) of exact requests with exact oracle, the hit count is \(H_\mathrm{plain}+\sum_{i\in S}1[\hat y_i\ne y_i]\). Thus the additional hits at fixed coverage count corrected mistakes directly. The all-query ceiling cannot establish better routing. The joint gate also tests the online call-rate gap and end-to-end energy.

## 5. CPU development results

These are CPU development observations with the specified local data. The 2T and byte fits use different adapters and checkpoints. CPU packed modules use the effective FP32 matrix. The interpreter verifies the additional FP16 activation and decode rounding separately.

### Signed 2T accuracy

The seed-811 pilot (pilot_2T.json) trained 208 updates with the complete prefix curriculum. Classification counts use 576 words per length. The perturbation probe compares every head at every position on the first 16 length-1024 words to the equivalently scheduled dense encoder.

| Placement | True hits 256 | True hits 1024 | Crossed hits 256 / 1024 | Max absolute ΔP | Max absolute Δβ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original dense | 576 | 576 | 24 / 24 | reference | reference |
| Classifier only | 576 | 576 | 24 / 24 | 0 | 0 |
| FFN and classifier | 576 | 576 | 24 / 24 | 6.22e−6 | 2.25e−5 |
| Transition only | 519 | 165 | 24 / 31 | 0 | 0 |
| Transition and observation bundle | 521 | 165 | 23 / 31 | 9.33e−6 | 2.84e−5 |
| Every linear map | 517 | 160 | 24 / 33 | 1.51e−5 | 4.02e−5 |

Full quantization fell to 27.78% at 1024. Transition alone fell to 28.65% with identical P and gain. The dense token-local run retained the original hit counts. Its maximum logit difference on the probe was 2.57e−5. The input-coordinate cache contains only learned pointwise features for each distinct letter, without pair products or target labels.

### Language and reconstruction

The byte pilot (pilot_LM.json) trained seed 2303 with 192 updates of 16 × 128. It scored the same 61,440 targets for every independent reset grid. \(D=\max(0,\mathrm{bpb}_{1024}-\mathrm{bpb}_{128})\). Zero D allows longer contexts to improve. It does not imply equal losses.

| Placement | 128 bpb | 512 bpb | 1024 bpb | D | Δ bpb at 1024 | Max ΔP, layer 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 2.952215 | 2.944902 | 2.943576 | 0 | 0 | 0 / 0 |
| Output | 2.957648 | 2.950434 | 2.949105 | 0 | +0.005529 | 0 / 0 |
| MIX | 2.961252 | 2.954172 | 2.952847 | 0 | +0.009271 | 0 / 0.009620 |
| Gate bundle | 2.964186 | 2.957648 | 2.955647 | 0 | +0.012072 | 0.027961 / 0.030141 |
| All | 2.975302 | 2.968285 | 2.966978 | 0 | +0.023402 | 0.027961 / 0.042091 |

The rank pilot (pilot_rank.json) separately trained 192 updates at M=1024, batch eight. Native rank went from 3.161190 bpb at 128 to 3.153612 at 1024. Packed rank went from 3.169791 to 3.162434, a 1024 penalty of **0.008822 bpb** and D=0. On a 1024-byte probe the relative logit error was 1.87245e−7 after exact expansion and 0.042223 after LUT4. Matrix relative Frobenius errors ranged from 0.07462 to 0.08203. Conversion preserved most of this checkpoint's performance. The checkpoint used half the byte pilot's training tokens and fewer trainables. Those two pilots cannot establish a quality tie to free dense training.

### Routing checks

In the shortened smoke case at 4096 there were 14 requests. Plain ADJ and plain RoPE each got one right. The online observer answered eight correctly with eight calls while online RoPE answered three correctly with two calls. With seven calls each both scored 7/14. Strict execution scored 14/14 on every arm. This illustrates why a higher online score alone is insufficient. The smoke models trained for only two updates.

A post-freeze CPU pilot (pilot_graph.json) then used the full 100 × 14 training budget, 70 calibration requests and all 280 evaluation requests. The reproduction script (graph_pilot.sh) uses the sealed model and scoring code. It leaves the frozen protocol unchanged. The following counts are correct answers out of 70 at exactly 35 executor calls per arm per length. The observer columns use normalized innovation squared. RoPE and diagonal use entropy.

| L | RoPE | Diagonal | Dense observer | MIX | Native rank → packed | MIX random | MIX posterior only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 50 | 53 | 51 | 52 | 51 | 46 | 42 |
| 1024 | 49 | 53 | 51 | 50 | 47 | 44 | 41 |
| 2048 | 49 | 52 | 48 | 48 | 50 | 44 | 42 |
| 4096 | 50 | 52 | 49 | 50 | 48 | 49 | 44 |

At 4096 plain ADJ scored 23/70. Strict verification scored 70/70 on each arm, as required. The online MIX router and RoPE both used 32 calls and scored 48 and 49 respectively. On all four cells pooled, MIX innovation and MIX entropy scored 200 and 197. Posterior-only scored 169. The exact executor improved accuracy substantially, but this evidence fails the **accuracy portion** of the matched-control criterion, including a one-hit deficit for both observer routers at 2048. Larger gains over plain ADJ do not establish better routing. The pilot used CPU FP32 effective weights and batch-four inference chunks. The live experiment uses singleton fused execution and separate timing windows. There is no CPU energy proxy or change of candidate.

## 6. Reproducibility receipts

Development receipts referenced below as `verification/*.json` are retained by the author and not committed. The sealed live verdict, the aborted first attempt, the CPU smoke verdict and both audit transcripts are committed under `gpu/` and `receipts/`.

**R4 passed 3/3.** All five stages produced identical JSON bytes across `-I -B`, `-I -O -B` and `-I -B -W error`. The AST scan found zero bare assertions. The run used Python 3.12.16, torch 2.15.0+cu132 and Triton 3.9.0. Maximum recorded R4 child peak RSS was 1,075,940 KiB. The largest separate pre-freeze training pilot peaked at 1,200,756 KiB. Runs were serialized. The verifier also checks the resource cap. The maximum host usage of a later device process is unknown.

| Receipt | Observations |
| --- | --- |
| R4 hashes (R4.json) and stage log (R4.log) | Five stages × three modes, no CUDA initialization, no unhandled warnings, no output drift. CPU timings here are verification costs only. |
| Exact and CPU (cpu.json) | 576 rational projective prefixes, 243 exact secant identities, 576 pairs each for S4 and 2T, 8,193-step stability check. Max FP64 posterior error 3.33e−16, analytic gradient 1.78e−15, FP32 forward 1.58e−6, gradient 8.56e−7. Prefix and reverse leakage zero. |
| Same CPU receipt | Caches reproduce full models through L=4096 plus three continuations within 8.35e−7 max absolute logit error. Converted models through five steps have ≤2.87e−7 relative error. The integer basis, Gram, exact VJP and 14 projection fixtures passed. Maximum pre-LUT FP64 forward/VJP relative error 9.94e−16. Reconstructed weights matched the independent inverse at reported precision. |
| Graph oracle in the CPU receipt | 280 balanced requests, 0 crossed hits, 1,456 additional random differential queries, 256 whole additions, 11 malformed inputs rejected. SHA-256 of the ordered balanced bytes and targets is `617ab9ddc87013c30466311d8003af75337ca8250e8d520b525a0908b4cff860`. |
| Triton interpreter (interpreter.json) | Literal forward/backward observer max error 7.16e−7, cached fused step 9.54e−7, diagonal 4.77e−7. Six direct packed fixtures matched the rounded reference exactly. Integrated one-token logit relative errors 4.36e−4 full and 3.33e−4 native rank versus effective FP32. |
| SM_86 cross-compile (sm86.json) | 30 inherited observer variants, six step/control variants, four rotations and 24 direct packed variants. 64 compiler checks with unloaded binaries, including 4096-square M=1 and M=16. Offline lowering gives no execution time or hardware parity guarantee. |
| [Smoke](receipts/CPU_SMOKE.json) | `CPU_SMOKE_ONLY`. Full length and placement grid on shortened training/test budgets. All six device gates `UNMEASURED_CPU`. Maximum trained-grid one-step relative error 2.69e−7 or less. Pinned data yielded 84,778 training windows after 62 exclusions. |
| [Replay audit](receipts/audit_cpu_smoke.json) | Recomputed the smoke verdict, rejected a missing arm, bad 2T count, modified routing count, changed graph label, enlarged observer cache and corrupted synthetic energy trace. Tested a threshold equality and rejected a tied graph speed. |

The compiler was given an explicit `GPUTarget("cuda",86,32)` with runtime driver access blocked during lowering. Interpreter tensors remained on the CPU. These are three distinct checks of algebra, kernel code and target compilation. Device parity is checked again inside the sole live run.

## 7. How the hardware claim will be resolved

For each L and each measured phase, choose throughput \(r\) in either tokens per second or tokens per joule. Let \(R\) denote plain RoPE, \(A\) dense ADJ and \(C\) the candidate. On one fixed workload
\[
\underbrace{r_C/r_R}_{\mathrm{joint}}
=\underbrace{r_A/r_R}_{\mathrm{core}}\;\underbrace{r_C/r_A}_{\mathrm{incremental}}.
\]
This is an identity with a measured common denominator. The two separately estimated medians of paired latencies need not multiply to the median joint speedup. Report the raw pairs as well. To ask about interaction, compare the all-Q incremental factor on ADJ against the all-Q incremental factor on RoPE. In a simplified serial model with fraction \(f\) of baseline time eligible for a kernel speedup \(s\), unchanged other work and normalized extra overhead \(h\), speedup would be \(1/(1-f+f/s+h)\). This illustrates how the activation lift, launch overhead, small matrix shapes or prefill can erase a large isolated GEMV advantage. No value of \(f\) or \(h\) is assumed by the gates.

The unmodified 64-wide learned controls are primary. A secondary matched pair inserts two random 4096-square maps, one after each mixer, on both backbones to test whether projection size changes the outcome. It uses the same transformed input convention and compares the direct packed product with its dense expansion. It cannot substitute for learned quality. The gates separately charge the M=1024 complete training step, including cross-entropy and backward, and the projection-level rank test including both VJPs.

| Gate | Main rejection condition | Live state |
| --- | --- | --- |
| KG-1 Integrity and resources | Wrong device, parity, source, telemetry, memory, cleanup or time failure | Unmeasured |
| KG-2 Dense observer retention | Any positive D, less than 0.10 bpb gain over diagonal, or any missed true 2T word, plus the registered control limits | Unmeasured |
| KG-3 Structured training and conversion | Failure to reproduce kernel and training wins, excessive rank conversion error, or positive packed rank drift | Unmeasured |
| KG-4 Destructive interference | MIX loses a 2T word, drifts or exceeds bpb or covariance/gain tolerances. Log all destructive placements. | Unmeasured |
| KG-5 Unified decode | MIX fails ≥1.05× latency, throughput and energy against either ADJ or RoPE at any length, cached or combined, or wins fewer than 16/21 pairs | Unmeasured |
| KG-6 Matched-control gain | Either observer router misses the equal-quota margins over RoPE, randomized routing or plain ADJ, the online call/accuracy limits, or 1.05× speed and energy in selective and strict modes at 1024–4096 | Unmeasured |

[The sealed protocol](PREREG.md) and [decision code](verdict.py) specify the precise inequalities and grids. All gates are conjunctive. Invalid data cannot pass. The wall-clock and VRAM requirements are enforced limits. Successful completion within them has **not** been demonstrated. The fixed minimum rate-window and warmup cost is about 113 seconds before paired trials, compilation, training, preflight, parsing, synchronization overruns and cleanup. A fixed deadline cannot guarantee the remaining work fits.

The primary output keys are `decode[L][prefill|cached|combined]`, `wide.grid`, `cached_quality`, `training`, `micro`, `lm`, `words`, `graph.grid`, `effects` and `resources`. For a future valid run read `composition.Kalman_FFN_Output_Q.tok_s.joint` and `.tok_j.joint` inside each decode phase, together with `paired` and `windows`. A combined call counts L+1 processed tokens. A cached-only call counts one. A strict graph window counts 14L prefix tokens. Gross NVML board joules exclude CPU electrical consumption even though CPU latency is charged.

## 8. Seals, verification and launch

The preregistration digest for [PREREG.md](PREREG.md) is `67cf43c2048d966bfbafc9e2269e04ce8aa847d6e6c8f67593b6913b261d3079`. The frozen [PREREG_SHA256SUMS](PREREG_SHA256SUMS) digest is `882c65eb8ab01c41ad38c29d494fa74b75c643fa1c99d2eecb03b62b7984223e` (amended manifest; the pre-amendment digest `8b3b5d0e22de57f571b3b5e10646154456effbdd2bc4d8200f9613ab991f64b8` is preserved at `receipts/PREREG_SHA256SUMS.pre_rss_amendment`, see PREREG_AMENDMENT_RSS.md). On the published tree the launcher and audit anchor the seal to the preserved manifest receipt digest; RENAMING.md maps every sealed entry to its published name. [SHA256SUMS](SHA256SUMS) additionally covers this report, the preregistration manifest and the receipts. The continuously written parent-process log and future live result are excluded. These local hashes detect changes relative to a retained digest. They provide no third-party timestamp.

### CPU-only replay

```bash
set -euo pipefail
cd studies/mixed-precision-csp1-zorn-braid
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TRITON_INTERPRET TRITON_FORCE_DISABLE_FP_FUSION
sha256sum --quiet -c SHA256SUMS
./verify.sh
```

The five-stage runner serializes checks and compares JSON byte-for-byte. To inspect individual stages instead, use the following in the same CPU-only shell.

```bash
py=python3
"$py" -I -B verify_cpu.py
TRITON_INTERPRET=1 "$py" -I -B verify_kernels.py
"$py" -I -B verify_kernels.py --offline-sm86
"$py" -I -B run_gpu_bench.py --device cpu --smoke
"$py" -I -B audit.py
```

The longer optional CPU pilots run separately via `"$py" -I -B pilot.py 2T`, `"$py" -I -B pilot.py LM`, `"$py" -I -B pilot_rank.py` and the graph pilot script (development receipts retained by the author). They print JSON. Retain the original sealed receipts.

### Future assigned RTX 3080 slot only

The following block assumes the assigned physical GPU is device 0. Run it once in a fresh shell. Substitute the assigned index if different. It is preserved as written before the live run, with paths localized to the published tree; the executed procedure and results are in README.md. A fresh re-run also requires the pinned data parquets under `data/`.

```bash
(
  set -euo pipefail
  cd studies/mixed-precision-csp1-zorn-braid
  printf '%s  PREREG_SHA256SUMS\n' 882c65eb8ab01c41ad38c29d494fa74b75c643fa1c99d2eecb03b62b7984223e | sha256sum -c -
  sha256sum --quiet -c SHA256SUMS
  test ! -e gpu/STAGE1_VERDICT.json
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  unset TRITON_INTERPRET TRITON_FORCE_DISABLE_FP_FUSION
  timeout --signal=KILL 340s python3 -I -B run_gpu_bench.py --device cuda
)
```

The first receipt is created exclusively and checkpointed atomically. Keep it and stderr even on failure. Exit 0 with a complete live PASS means all six gates passed. Exit 1 with a complete KILL means at least one scientific threshold failed. INVALID, INCOMPLETE, absent receipts, exceptions and timeouts do not provide a pass. An approximately 336 s cooperative guard, 339.5 s process watchdog and 340 s outer timeout protect the slot. NVML is loaded only in the explicit live path. Sampled whole-board use must stay strictly below 4 GiB. The allocator is capped at 2.5 GiB or less depending on initial headroom. Sampling cannot exclude unobserved spikes from other processes.

After a completed PASS or KILL, recompute the saved verdict without touching the device.

```bash
CUDA_VISIBLE_DEVICES="" python3 -I -B audit.py gpu/STAGE1_VERDICT.json
```

This replays the published arithmetic, graph decisions, raw time ratios and energy integrals. It cannot independently authenticate the physical origin of the trace. Retain the preregistration digest externally alongside the first receipt for comparison.
