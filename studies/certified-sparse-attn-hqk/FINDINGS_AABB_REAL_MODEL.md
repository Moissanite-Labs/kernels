# Real Qwen2.5 decode on RTX 3080 Laptop
**No joint speedup.** Dense Triton won time and gross board energy in all 12 cases. The per-head mass oracle allowed substantial pruning.
At 32K the value-weighted path skipped 74.39% to 79.29% of V head-blocks but still scored every key. Two-box screening skipped only 0.67% to 3.98% of both K and V.
The value-weighted path edged Flash in 4/12 intervals, at most 1.041x. Its best dense-relative speedup was 0.758x. Small differences are inconclusive.

## Final dense queries, BF16, all layers, 32K, budget 0.01
F = Flash SDPA, D = dense Triton, V = value weighted. One graph interval per arm. NVML gross GPU estimates exclude wall power and have limited sensor resolution.

|Qwen2.5|V pruned|F / D / V ms per layer-step|F / D / V mJ per layer-step|
|---|---:|---:|---:|
|0.5B|79.29%|0.07603 / 0.05194 / 0.08436|6.049 / 3.887 / 6.164|
|1.5B|74.39%|0.13134 / 0.10140 / 0.13374|10.471 / 7.257 / 9.887|
|3B|75.64%|0.13155 / 0.10212 / 0.14636|10.477 / 7.740 / 10.997|

## What limits pruning
Across 2,016 final-query heads on 0.5B and 1.5B at 4K, 8K and 16K, temporal B=16, the exact per-head mass frontier averaged 64.29% at 0.01.
The sharp rule takes the longest prefix of sorted eligible masses summing to at most ε/(1+ε). Shared sibling masks left 28.21%. A worst-block-cost rule gave 30.54%.
At ε of 0.005, 0.001, 0.0001 and 0.000001 the respective per-head rates were 56.23%, 39.26%, 21.82% and 6.48%. A strict peak gap of 18 gave 5.09%.
At 0.01 the ball, AABB, two-box and true-peak envelopes gave 0.34%, 1.14%, 2.27% and 44.44%. Mean geometric slack was 30.26, 16.17 and 12.58 logits.
Exact mass gave 57.42% at B=64 and 55.84% for B=16 semantic grouping. Removing BOS or window protection separately gained only 0.02 or 0.27 points.
The first four tokens carried 29.99% mean mass. Forced deletion caused 1.145 mean per-head relative L2. Protection was inexpensive.
794 observations could drop at least 80%, while 138 allowed less than 20%. Forcing 80% removal cost 0.30% versus 27.15% mean mass in those groups.
Forcing one head at a time gave 3.00e-8 versus 2.24e-5 mean KL with FP32 final-query arithmetic. BF16 gave 0.000723 versus 0.000698. No top-1 flips.
Forcing the 33 most versus least prunable heads together gave 4.98e-8 versus 0.000718 mean FP32 KL across six queries. Six queries cannot establish a universal KL law.
At 16K, 0.5B layer 9 head 9 placed 64.47% of attention on successors of earlier token matches and could drop 951/1024 blocks. This is an induction proxy.

## Teacher forcing and certification
Across 12 samples of 32 targets, mass ε=0.01 averaged 64.88% pruning, 0.00891 relative L2, 0.999972 cosine, 0.001124 KL and 98.70% top-1. Five samples fell below 98%.
The zero-drop control gave 0.000958 KL. The gap-18 ablation pruned 5.29% with 0.000992 KL. Arithmetic can change predictions.

Full WikiText-2 test, 298,939 target tokens in 73 segments per model, context reset every 4,096 targets. Causal quota at ε=0.01 / zero-drop control. ΔPPL is branch minus dense BF16.

|Model|Pruned %|KL in nats|ΔPPL|Top-1 agreement %|
|---|---:|---:|---:|---:|
|0.5B|24.603789 / 0.000000|0.0010024923 / 0.0010026813|-0.0012370854 / -0.0026357260|98.192273 / 98.198964|
|1.5B|18.321038 / 0.000000|0.0009457119 / 0.0009411548|-0.0001582400 / -0.0007742045|98.432791 / 98.424093|
|3B|16.804917 / 0.000000|0.0008611826 / 0.0008584924|+0.0000982017 / +0.0000560496|98.513409 / 98.498690|

The value certificate includes renormalization and bounds absolute attention error. It gives no downstream KL guarantee.
Zero violations in 12,042,240 FP64 geometry and 21,000,384 device head-block checks. All 1,008 synthetic needle trials passed. Gaussian drops were 0/602,112.
See explorer.html, heads.csv, timing.csv, trajectories.csv, corpus.csv and METHODS.md for the full curves, protocols, limitations and reproduction.
GPU memory at sealing was 2 MiB. SHA256SUMS covers the deliverable except itself.
