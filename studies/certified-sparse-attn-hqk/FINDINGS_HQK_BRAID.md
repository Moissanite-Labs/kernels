# Signed Hadamard screening on real Qwen2.5 decode
**The 4-bit screen cleared 30% per head. Dense Triton still won every latency and energy comparison.**
One final dense query per layer and head on 12 BF16 replays. Temporal B=16, first block and last 128 tokens protected. Percentages include protected blocks.

## FP64 progressive selection, 3B at 32K
Affine groups of 64, residual norms on orthogonal groups of eight. Slack is mean excess over the true block maximum. Pruning skips full K and V per query head.

|Bits|Slack raw / rotated|Pruned % raw / rotated at 0.01|Rotated % at 0.005 / 0.001|Rotated shared % at 0.01|
|---|---:|---:|---:|---:|
|2|30.443553 / 23.652651|0.04044 / 0.04645|0.03009 / 0.00992|0.000678|
|3|12.022048 / 9.599130|5.08440 / 7.04354|5.24538 / 2.54618|0.760227|
|4|5.579620 / 4.307466|27.22821 / 32.23131|25.96910 / 14.92454|9.454346|

The lowest tested mean slack on 3B at 32K was 4.307465737 logits. Rotation reduced mean key kurtosis from 10.64873 to 2.86377 and peak/RMS from 5.02547 to 2.75212. These results use one sign draw.
With rotated affine 4-bit groups, Cauchy-Schwarz / Hölder / subspace pruning was 30.281 / 14.837 / 32.231%. Subspace symmetric groups / affine whole tokens gave 26.030 / 27.372%.
On this replay ball / AABB / two boxes / true peak / mass oracle gave 0.27 / 0.52 / 1.21 / 53.67 / 74.07%. The earlier six-replay means were 0.34 / 1.14 / 2.27 / 44.44 / 64.29%.

## Rotated affine 4-bit subspace results by model, ε=0.01
|Model|Head pruning % at 4K / 8K / 16K / 32K|32K slack raw / rotated|32K shared %|32K mass oracle %|
|---|---:|---:|---:|---:|
|0.5B|20.750 / 23.719 / 30.949 / 35.232|17.18766 / 13.47966|9.748|77.937|
|1.5B|15.747 / 18.259 / 25.910 / 29.530|16.46653 / 11.30540|8.686|72.901|
|3B|17.923 / 22.092 / 28.435 / 32.231|5.57962 / 4.30747|9.454|74.067|

## RTX 3080 Laptop, warmed attention graphs, milliseconds and gross board mJ per layer-step
F = Flash SDPA, D = dense Triton, Q = fused INT4 screen with equal quotas, S = packed screen with 32 extra witnesses, sorting and sparse gather. Static cache packing excluded.

|Model|Q / S pruned %|F / D / Q / S ms|F / D / Q / S mJ|
|---|---:|---:|---:|
|1.5B 16K|9.33 / 25.01|0.07423 / 0.05413 / 0.22691 / 0.19890|5.368 / 4.218 / 16.801 / 14.677|
|1.5B 32K|10.49 / 28.45|0.13116 / 0.10132 / 0.43155 / 0.42710|10.403 / 7.970 / 33.274 / 32.915|
|3B 16K|10.17 / 27.42|0.07494 / 0.05484 / 0.28952 / 0.24426|5.900 / 3.974 / 21.640 / 18.430|
|3B 32K|10.71 / 30.72|0.13006 / 0.10190 / 0.54906 / 0.53455|10.164 / 8.091 / 43.796 / 42.664|

At 3B 32K, S took 5.25× dense time. Only 8.51644% of KV blocks were unused by all siblings. NVML measures gross GPU board energy, excludes wall power and has limited time resolution.
Ideal break-even width b* = 32 × fraction pruned − 5.25 metadata bits per coordinate. At 3B 32K, per-head / shared b* was −1.822971 / −4.943793 for Q and 4.581896 / −2.524740 for S. Sorting and rereads cost extra.
Zero violations in 4,777,574,400 real FP64 token intervals, 298,598,400 block checks and 5,603,328 GPU block audits. Needle recall 30,240/30,240 across repeated settings on 168 queries.
Gaussian progressive selection dropped 17,427/15,482,880 blocks with zero budget violations. Equal quotas allowed 0/86,016 drops. See METHODS.md, hqk.csv, hqk_timing.csv and explorer.html.
