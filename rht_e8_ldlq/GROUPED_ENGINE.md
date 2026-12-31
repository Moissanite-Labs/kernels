# Two scales per row on the packed H64 decoder

The G checkpoints keep the D rank bytes and replace each FP32 row scale with two FP16 scales. Each covers half the input channels. The [specialization](grouped_engine.c) reads the same 12- or 15-byte packets of eight E8 ranks as the packed kernel. Width 1536 splits cleanly after twelve packets. Width 576 splits its fifth packet at channel 288. The kernel assigns its first eight VNNI dwords to the left accumulator and the other eight to the right. Each side removes its own dictionary bias and applies its scale in FP64. The [adaptive pool and fused activation conversion](ENGINE.md) use the same schedule. These are separate shared-host trials. Compare methods within this table.

## Interleaved measurements

Each round shuffles the 16 cases. Five rounds follow one discarded warmup under concurrent study workloads. Each trial uses prompt IDs 1116 and 446 and times 12 greedy steps. Sampled one-minute loads span 16.15 to 18.41. The linear subtotal includes all 210 projections and 120 input conversions per token. Full includes the transformer, tied FP32 vocabulary head and greedy selection. Values are medians [IQR width] over trial averages. Throughput uses the reciprocal of each trial average. [Raw nanoseconds, trial order and quartiles](results/grouped_engine_time.json).

| Payload | Threads | Linear ms/tok | Linear tok/s | Full ms/tok | Full tok/s |
|---|---:|---:|---:|---:|---:|
| RHT64 E12 G | 1T | 23.376764 [2.023869] | 42.777521 [3.584517] | 45.781748 [6.504391] | 21.842766 [2.867763] |
| RHT64 E12 G | 2T | 13.573099 [0.440255] | 73.675142 [2.320821] | 26.446055 [1.080067] | 37.812823 [1.493385] |
| RHT64 E12 G | 4T | 8.518794 [0.919480] | 117.387508 [12.087675] | 19.777022 [3.364603] | 50.563730 [7.505285] |
| RHT64 E12 G | 8T | 7.586036 [4.182394] | 131.821146 [95.340827] | 15.617871 [4.624874] | 64.029214 [18.974531] |
| RHT64 E15 G | 1T | 27.144725 [2.793595] | 36.839570 [3.695925] | 50.038499 [5.955934] | 19.984612 [2.606367] |
| RHT64 E15 G | 2T | 14.741611 [0.767615] | 67.835193 [3.403485] | 29.846121 [1.787053] | 33.505192 [1.980399] |
| RHT64 E15 G | 4T | 8.940335 [0.431831] | 111.852630 [5.547558] | 18.738786 [1.059279] | 53.365251 [2.960366] |
| RHT64 E15 G | 8T | 6.470603 [0.764002] | 154.545114 [18.114473] | 14.719375 [0.969056] | 67.937669 [4.440756] |
| INT2 WS | 1T | 7.265316 [0.483978] | 137.640259 [8.679511] | 27.336164 [1.205895] | 36.581578 [1.665987] |
| INT2 WS | 2T | 5.551528 [0.996868] | 180.130577 [36.458425] | 20.374835 [2.591599] | 49.080153 [6.625855] |
| INT2 WS | 4T | 4.468155 [0.574250] | 223.806044 [28.275611] | 16.008880 [2.327378] | 62.465332 [9.381668] |
| INT2 WS | 8T | 2.608001 [0.902674] | 383.435375 [106.114310] | 11.303422 [2.566735] | 88.468787 [16.958447] |
| Q2_K | 1T | 18.459698 [1.660570] | 54.172067 [4.856246] | 41.692687 [4.170900] | 23.985022 [2.420425] |
| Q2_K | 2T | 12.085149 [11.738408] | 82.746190 [59.224669] | 26.276042 [19.802589] | 38.057482 [20.309339] |
| Q2_K | 4T | 7.381435 [0.592205] | 135.475014 [11.651934] | 17.776135 [0.879066] | 56.255200 [2.794698] |
| Q2_K | 8T | 4.943446 [1.768282] | 202.288026 [68.639502] | 13.523647 [3.870809] | 73.944550 [20.217172] |

## Verification

The [NumPy reference](engine.py) broadcasts each scale over its half-row before a direct FP64 matrix product. Both grouped payloads at 1T and 8T matched exactly on two real prefix tokens and one greedy continuation across every projection. That covers 1,866,240 raw dots, 1,175,040 transformed floats, 1,175,040 INT8 ticks, 1,440 activation steps, 589,824 logits and 12 greedy choices. [Optimized](results/grouped_engine_check.json) and [ASan + UBSan](results/grouped_engine_sanitize.json) trace digests agree. The two scalar controls reproduced the prior 14-token logit hashes.
