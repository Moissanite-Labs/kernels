# Two scales per row on the packed H128 decoder

The G checkpoints keep the D rank bytes and replace each FP32 row scale with two FP16 scales. Each covers half the input channels. The [specialization](grouped_engine.c) reads the same 12- or 15-byte packets of eight E8 ranks as the packed kernel. Width 1536 splits cleanly after twelve packets. Width 576 splits its fifth packet at channel 288. The kernel assigns its first eight VNNI dwords to the left accumulator and the other eight to the right. Each side removes its own dictionary bias and applies its scale in FP64. The [adaptive pool and fused activation conversion](ENGINE.md) use the same schedule. The H128 build combines neighboring H64 blocks with a final normalized butterfly before measuring the activation peak. The last block of a 576-channel input stays H64. These are separate shared-host trials. Compare methods within this table.

## Interleaved measurements

Each round shuffles the 16 cases. Five rounds follow one discarded warmup under concurrent study workloads. Each trial uses prompt IDs 1116 and 446 and times 12 greedy steps. Sampled one-minute loads span 17.36 to 18.11. The linear subtotal includes all 210 projections and 120 input conversions per token. Full includes the transformer, tied FP32 vocabulary head and greedy selection. Values are medians [IQR width] over trial averages. Throughput uses the reciprocal of each trial average. [Raw nanoseconds, trial order and quartiles](results/wide_engine_time.json).

| Payload | Threads | Linear ms/tok | Linear tok/s | Full ms/tok | Full tok/s |
|---|---:|---:|---:|---:|---:|
| RHT128 E12 G | 1T | 21.862628 [1.499425] | 45.740154 [3.107220] | 42.623366 [4.711033] | 23.461310 [2.431088] |
| RHT128 E12 G | 2T | 11.535005 [0.591018] | 86.692639 [4.367488] | 23.238890 [1.581750] | 43.031315 [2.808610] |
| RHT128 E12 G | 4T | 7.072509 [0.294578] | 141.392542 [6.059088] | 16.220370 [1.261842] | 61.650874 [4.991686] |
| RHT128 E12 G | 8T | 5.563085 [1.270017] | 179.756387 [42.662230] | 14.245023 [4.310207] | 70.199955 [21.830554] |
| RHT128 E15 G | 1T | 24.025031 [1.395258] | 41.623256 [2.516874] | 41.673664 [8.510473] | 23.995970 [4.244807] |
| RHT128 E15 G | 2T | 14.045976 [1.059233] | 71.194769 [5.116286] | 27.360072 [1.159127] | 36.549611 [1.546822] |
| RHT128 E15 G | 4T | 8.101200 [1.685467] | 123.438497 [24.752047] | 17.562042 [3.282463] | 56.940988 [10.475356] |
| RHT128 E15 G | 8T | 7.854259 [4.278827] | 127.319454 [57.887622] | 16.815171 [6.316660] | 59.470104 [22.056569] |
| INT2 WS | 1T | 8.014791 [1.108266] | 124.769318 [17.919515] | 25.257256 [2.458976] | 39.592582 [3.560764] |
| INT2 WS | 2T | 5.509088 [1.648184] | 181.518242 [67.178739] | 18.401299 [3.971560] | 54.343991 [12.657224] |
| INT2 WS | 4T | 3.232963 [0.569150] | 309.313770 [46.339693] | 12.687185 [0.938314] | 78.819692 [5.469483] |
| INT2 WS | 8T | 2.582695 [0.291473] | 387.192473 [41.978278] | 10.775300 [0.465040] | 92.804838 [4.030028] |
| Q2_K | 1T | 17.877450 [4.974335] | 55.936388 [14.476040] | 36.320972 [11.156585] | 27.532303 [7.454839] |
| Q2_K | 2T | 9.832031 [0.482226] | 101.708391 [4.926764] | 22.693552 [1.341425] | 44.065380 [2.734584] |
| Q2_K | 4T | 5.744527 [0.341868] | 174.078746 [10.219395] | 14.902054 [0.639713] | 67.104843 [2.971237] |
| Q2_K | 8T | 5.016610 [1.767379] | 199.337790 [61.259792] | 13.764741 [2.823487] | 72.649386 [14.198369] |

## Verification

The [NumPy reference](engine.py) broadcasts each scale over its half-row before a direct FP64 matrix product. Both grouped payloads at 1T and 8T matched exactly on two real prefix tokens and one greedy continuation across every projection. That covers 1,866,240 raw dots, 1,175,040 transformed floats, 1,175,040 INT8 ticks, 1,440 activation steps, 589,824 logits and 12 greedy choices. [Optimized](results/wide_engine_check.json) and [ASan + UBSan](results/wide_engine_sanitize.json) trace digests agree. The two scalar controls reproduced the prior 14-token logit hashes.
