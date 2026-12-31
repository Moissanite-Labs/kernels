# Report: CUDA-Graph L2 Crossover and Learned Symbolic Routing on the RTX 3080

29 December 2026. Live device run complete and audited. CPU replay of the sealed receipt exits 0.

## Verdict

The preregistered overall verdict is KILL. Five of the six registered gates pass. Gate 1 fails on exactly one condition: the preregistration demanded a pooled tok/s ratio of at least 2.00x over RoPE at every L=2048 cell, including the toy width d=256, and that cell measured 1.9117x, which is 4.4% below the floor. No threshold was changed after the run; the sealed preregistration predates the data.

## What ran

One prospective run on the assigned NVIDIA GeForce RTX 3080 Laptop GPU (8 GiB, SM_86, 4 MiB L2) under the sealed protocol in `PREREG_DOOR45.md`. Fourteen paired cells cover widths 256, 1024, 2048 and 4096 at context lengths 256, 1024 and 2048, plus 8- and 12-layer stacks at width 2048 and length 2048.

Each cell times three arms on one stream: dense RoPE, dense FP32 Kalman, and packed Zorn 8D LUT4 Kalman inside CUDA graphs. Energy comes from gross NVML whole-board power at 10 ms nominal polling, with no idle subtraction.

| Run resource | Value |
| --- | ---: |
| Wall time (receipt field `wall_s`) | 201.58 s (limit 280 s) |
| Peak sampled board memory | 3,065,184,256 B (2.85 GiB), under the 4 GiB sampled limit |
| Peak allocated VRAM | 2,283,821,568 B (2.13 GiB) |
| Peak reserved VRAM | 2,466,250,752 B (2.30 GiB) |
| Allocator cap | 2,684,354,560 B (2.5 GiB) |
| Exit allocated VRAM | 0 B |
| Host peak RSS | 2,417,000 KiB (2.31 GiB), under the 6 GiB limit |
| Power source | NVML, whole board |

## Gate results

| Gate | Registered condition | Result | Decisive measurement |
| --- | --- | --- | --- |
| Gate 1 | At least 2.00x pooled tok/s over RoPE at every L=2048 cell; at d>=2048 at least 1.25x over dense Kalman and a strict win over RoPE | KILL | d=256, L=2048 measured 1.9117x. Other L=2048 cells: 4.18x (d=1024), 6.31x (d=2048, 4 layers), 6.30x (8 layers), 6.37x (12 layers), 8.28x (d=4096). Incremental over dense Kalman at d>=2048: 4.10x to 5.86x |
| Gate 2 | Signed 2T words exact, crossed controls at chance, drift at most 0.001 bpb, mixed penalty at most 0.015 bpb, destructive transport control | PASS | 3,456/3,456 exact across seeds 811, 823, 827; 0.0000 positive drift on byte seeds 2303, 2311, 2333; max mixed penalty +0.009272 bpb; transport control loses 411/576 hits |
| Gate 3 | Gate 1 cells in gross NVML tok/J, with 1.20x replacing 1.25x | PASS | Joint over RoPE at L=2048: 2.81x (d=256) to 8.30x (d=4096). Incremental over dense Kalman: 1.74x to 5.87x |
| Gate 4 | At each width at least 95% exact, at least 25 pp over innovation routing, swap and false-trigger rates under 5% | PASS | 280/280 (100%) exact, minimum gain +31.43 pp, 0/280 matched-twin swaps, 1/560 false triggers, 0 verifier vetoes |
| Gate 5 | Strictly increasing geometric mean incremental tok/s across widths, a measured win, positive fitted slope | PASS | 1.495x, 2.594x, 4.143x, 5.858x at d=256, 1024, 2048, 4096; fit R² = 0.999912, slope 17.25 us/MiB; first tested win at d=256 |
| Gate 6 | Wall time at most 280 s, memory limits, zero exit allocation, full replay, 18 registered negative tests rejected | PASS | 201.58 s, exit allocated 0 B, replay true, 18/18 mutations rejected |

## The full 14-cell table

Pooled ratios over two synchronized whole-board windows per arm. Joint compares the packed arm against RoPE. Incremental compares it against the dense FP32 Kalman observer, which isolates the projection backend because both Kalman arms share the observer, seed state and embeddings.

| Cell | Joint tok/s vs RoPE | Joint tok/J vs RoPE | Incremental tok/s vs dense Kalman | Incremental tok/J vs dense Kalman |
| --- | ---: | ---: | ---: | ---: |
| d=256, L=256 | 1.7634x | 2.1589x | 1.4986x | 1.7373x |
| d=256, L=1024 | 1.8159x | 2.4219x | 1.4929x | 1.6985x |
| d=256, L=2048 | 1.9117x | 2.8067x | 1.4945x | 1.7413x |
| d=1024, L=256 | 3.3597x | 3.9657x | 2.5888x | 3.0974x |
| d=1024, L=1024 | 3.7426x | 4.3778x | 2.5931x | 2.9964x |
| d=1024, L=2048 | 4.1764x | 4.9311x | 2.5990x | 3.0759x |
| d=2048, L=256 | 5.6750x | 5.6493x | 4.1522x | 4.1529x |
| d=2048, L=1024 | 5.9461x | 5.9542x | 4.1441x | 4.1313x |
| d=2048, 4 layers, L=2048 | 6.3062x | 6.3696x | 4.1316x | 4.1679x |
| d=2048, 8 layers, L=2048 | 6.2983x | 6.2751x | 4.1034x | 4.1142x |
| d=2048, 12 layers, L=2048 | 6.3714x | 6.3791x | 4.1457x | 4.1038x |
| d=4096, L=256 | 7.8594x | 7.8422x | 5.8624x | 5.8652x |
| d=4096, L=1024 | 8.0527x | 8.0487x | 5.8561x | 5.8488x |
| d=4096, L=2048 | 8.2818x | 8.2964x | 5.8550x | 5.8665x |

## Gate 1 disclosure

The single failing condition is the 2.00x tok/s floor at d=256, L=2048, which measured 1.9117x. The same cell passes the energy version of the floor at 2.8067x tok/J, so the miss is throughput only, at the toy width where fixed launch costs dominate.

Every real width clears the floor with margin. At L=2048 the joint tok/s ratios are 4.18x at d=1024, 6.31x at d=2048 with 4 layers, 6.30x with 8 layers, 6.37x with 12 layers, and 8.28x at d=4096. The incremental ratios over dense Kalman at d>=2048 run from 4.10x to 5.86x, far above the registered 1.25x, and every d>=2048 cell strictly beats RoPE.

The verdict stands as preregistered. The floor was sealed before the run and applies to every L=2048 cell including d=256; the data did not move it.

## Quality preservation (Gate 2)

Signed binary tetrahedral (2T) word composition stays exact under the packed arm. All 3,456 comparisons are correct: 576 ordered pairs at each of lengths 256 and 1024 on seeds 811, 823 and 827, with the FP32 observer and the mixed arm identical.

Byte prediction on seeds 2303, 2311 and 2333 shows 0.0000 positive bpb drift for both dense and mixed arms, trained at length 128 and evaluated zero-shot at 1024. The maximum mixed penalty is +0.009272 bpb against the registered 0.015 limit.

The destructive control confirms the boundary is algebraic. Quantizing the signed quaternion transport drops seed 811 to 165/576 at L=1024, losing 411 hits, while FFN and output quantization lose none.

## Energy per token (Gate 3)

Gross NVML tok/J tells the same story as throughput with one difference: the toy width passes here. At L=2048 the joint tok/J ratios over RoPE are 2.81x at d=256, 4.93x at d=1024, 6.37x at d=2048 with 4 layers, 6.28x with 8 layers, 6.38x with 12 layers, and 8.30x at d=4096.

Incremental tok/J over dense Kalman at L=2048 runs 1.74x at d=256, 3.08x at d=1024, 4.17x at d=2048 and 5.87x at d=4096, all above the registered 1.20x.

## Learned symbolic routing (Gate 4)

The learned low-rank trigger plus typed executor plus Riccati verifier answers 280/280 held-out symbolic graph queries exactly, 70 at each of widths 256, 1024, 2048 and 4096. Online innovation routing answers 184/280 on the same queries.

The minimum gain over innovation routing is +31.43 percentage points. Matched-twin swaps are 0/280, false triggers on the 560 registered negatives are 1/560, and the verifier issued 0 vetoes.

## Width scaling and the L2 crossover (Gate 5)

The geometric mean incremental tok/s speedup across the three lengths rises strictly with width: 1.495x at d=256, 2.594x at d=1024, 4.143x at d=2048 and 5.858x at d=4096. The per-length curves are nearly identical, so the trend is not an artifact of one context length.

The preregistered bandwidth fit gives a slope of 17.25 us per MiB, an intercept of 59.37 us and R² = 0.999912. The first tested win is at d=256, so the empirical crossover width sits below 256 and the grid provides an upper bound only.

CUDA-graph capture also inverts the slowdown an earlier ungraphed variant showed at d=256, from 0.47x eager replay to 1.50x graphed.

## Resources and mutation audit (Gate 6)

The suite finished in 201.58 s against the 280 s limit. Peak sampled board memory was 2.85 GiB against the 4 GiB sampled limit, exit allocated VRAM was 0 B, and host peak RSS was 2.31 GiB against the 6 GiB limit.

The CPU audit replays the sealed receipt and rejects all 18 registered mutations, covering the seal, grid completeness, cache growth, numerical probes, quality predictions, routing labels, energy integration, resource limits and gate decisions.

```bash
export CUDA_VISIBLE_DEVICES=""
python3 -I -B audit45.py gpu/STAGE1_VERDICT.json
sha256sum -c PREREG_SHA256SUMS
```

Exit 0, `replay: true`, 18/18 rejected. Receipt SHA-256 `c0635447126920bae5a8b945198499ee7d9fb88167b59dbf0b93d2f8e3254ba6`, preregistration SHA-256 `0370ced646361102aac243884b6dfc7b252315f372b8093bd53012058a7b1cea`.

## Apple Silicon M1 Max SLC-crossover handoff for orda-aska

The RTX 3080 Laptop GPU in this study has a 4 MiB L2 cache; the receipt records `l2_bytes = 4194304`. The Apple M1 Max has a 48 MiB system level cache, twelve times larger, in front of unified memory with 400 GB/s bandwidth and no separate host-device transfer.

The preregistered roofline model charges each token the max of compute time and memory time, where memory time splits at the on-chip cache capacity C: bytes up to C move at cache bandwidth and the rest at DRAM bandwidth. On the RTX 3080 the fitted marginal cost is 17.25 us per MiB beyond cache.

Every tested width already wins on the RTX 3080, so the empirical crossover width sits below 256. In this model the cache-resident region scales with the square root of C, so a 12x larger cache moves the predicted boundary out by about 3.46x in width, to roughly d = 886.

That puts d=1024 near the predicted SLC boundary on M1 Max and leaves d=2048 and d=4096 in the regime where unified bandwidth decides. This is a model-based prediction, not a measurement.

Two tests are proposed for orda-aska on M1 Max silicon. First, rerun the same sealed 14-cell grid under Metal or MLX with C = 48 MiB, preregistering the expected crossover bracket of d=1024 versus d=2048 before running.

Second, re-verify the Gate 2 and Gate 4 results, which are hardware-independent algebra and should reproduce exactly. The throughput and energy numbers themselves are hardware-dependent and will not transfer.

## Reproduction

The audit and seal check above run on CPU in seconds. The full serial CPU protocol, including the smoke run and the offline compiler and interpreter checks, is driven by `verify.sh` and takes several minutes. The live CUDA run requires the assigned RTX 3080 slot and the launcher `launch45.sh`; it refuses to start if a verdict receipt already exists.
