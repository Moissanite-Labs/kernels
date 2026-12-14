# Fused RHT64 batch-one decode on the i9-11900H

All timed RHT64 payloads use full block LDLQ and zero escapes. D keeps the initial row scale, while L refines it by Euclidean least squares using FP32 products and FP64 sums. The two have identical rank bytes. Each of 30 layers converts four distinct inputs. Q/K/V share one conversion and gate/up share another. The C11 routine reads FP32 activations, applies deterministic signs, runs six Sylvester stages, scales by 1/8, then rounds to nearest even with a binary64 step of peak / 127. The unrotated INT2 WS and Q2_K controls share these group boundaries and skip the transform. the packed kernel supplies the packed AVX-512 VNNI kernels. Q2_K uses its local 84-byte implementation.

## What the tile scheduler changes

A persistent pthread team spans one sequence, including the calling thread. Each group shares a single atomic tile counter. Width 576 uses 64-row tiles and width 1536 uses 32-row tiles. The tied FP32 vocabulary head uses 256-row tiles. The leader may redo a still-unpublished tile after the queue empties. Only one completed copy wins the release compare-and-exchange. A preempted worker can miss entire subsequent groups and rejoin the current one. The static control uses the same team, tiling, weights and kernels with fixed cyclic ownership and waits for every assigned tile.

A worker writes to its own 64-byte-aligned scratch area. Each publication flag has its own line. The counter and current job pointer are intentionally shared. Read-only worker metadata has a separate line from leader cursors. After acquire, the leader copies the winning tile before releasing the next job, which orders the next reuse of that scratch. Job inputs and flags remain allocated through pthread join to protect late readers. This layout prevents worker output false sharing by construction. No hardware coherence counter was measured.

## Interleaved timings

Each of seven measured rounds randomly permutes all combinations after a discarded round. Every trial uses prompt IDs 1116 and 446 followed by 12 greedy steps, with no reuse of old logits. CLOCK_MONOTONIC_RAW records linear and full durations in C. Linear includes conversion, scheduling, dot products and rescaling for all 210 projections. Its reciprocal is a subtotal rate. Full includes embedding, RMS, RoPE, KV attention, residuals, SwiGLU, the tied head and greedy selection. Both exclude prompt tokens, thread and arena setup, teardown and Python. Threads use OS scheduling. Study fitting and scoring paused for the first run. Concurrent work resumed for a second run on the same machine. Both runs share the host with outside tasks. Compare arms within each run. CPU frequency and temperature were uncontrolled.

Each entry gives median [IQR width] over seven trial averages. Throughput quartiles use individual trial reciprocals. Replay counts include prompt steps, the head and all seven measured trials. A replay can be triggered by a normally finishing worker. It does not establish a preemption.

### Study workloads paused

18 combinations. One-minute host loads were 16.35 before and 15.13 after timing. [Raw trial totals, per-worker tile counts, order and unrounded quartiles](results/engine_time.json).

| Payload | Threads | Linear ms/tok | Linear tok/s | Full ms/tok | Full tok/s | Replays |
|---|---:|---:|---:|---:|---:|---:|
| RHT64 E12 L | 1T | 5.489270 [0.764597] | 182.173569 [26.469946] | 13.972308 [1.767913] | 71.570137 [10.310041] | 0 |
| RHT64 E12 L | 2T | 3.276357 [0.133037] | 305.217006 [12.831587] | 8.376016 [0.628301] | 119.388499 [8.752991] | 4054 |
| RHT64 E12 L | 4T | 1.862179 [0.054426] | 537.005256 [16.236314] | 6.377133 [0.135204] | 156.810282 [3.385198] | 6302 |
| RHT64 E12 L | 8T | 1.592777 [0.097897] | 627.834312 [40.069269] | 6.508899 [0.303560] | 153.635824 [7.207923] | 7683 |
| RHT64 E12 L | 8T static | 1.745806 [0.179559] | 572.801303 [59.442070] | 6.653997 [0.414390] | 150.285620 [9.120019] | 0 |
| RHT64 E15 L | 1T | 6.183408 [0.600894] | 161.723125 [15.852886] | 13.756500 [2.765660] | 72.692906 [12.777084] | 0 |
| RHT64 E15 L | 2T | 3.819481 [0.124348] | 261.815676 [8.635532] | 8.924454 [0.443099] | 112.051673 [5.527346] | 3700 |
| RHT64 E15 L | 4T | 2.092240 [0.070011] | 477.956716 [15.662697] | 6.537536 [0.115919] | 152.962821 [2.690310] | 7087 |
| RHT64 E15 L | 8T | 1.818479 [0.242660] | 549.910067 [70.734345] | 6.957620 [0.708052] | 143.727312 [14.169647] | 7786 |
| RHT64 E15 L | 8T static | 2.001178 [0.130582] | 499.705611 [34.331281] | 7.041601 [0.916057] | 142.013154 [17.794063] | 0 |
| INT2 WS | 1T | 2.990712 [0.263420] | 334.368585 [29.141219] | 10.576420 [1.175568] | 94.549952 [10.329573] | 0 |
| INT2 WS | 2T | 1.839938 [0.109321] | 543.496648 [33.246043] | 6.976116 [0.366720] | 143.346247 [7.759940] | 2164 |
| INT2 WS | 4T | 1.224591 [0.154110] | 816.599230 [99.222788] | 5.860091 [0.604401] | 170.645814 [16.938843] | 5444 |
| INT2 WS | 8T | 1.053487 [0.093190] | 949.228910 [77.756863] | 5.956987 [0.417274] | 167.870109 [11.589382] | 6350 |
| Q2_K | 1T | 8.194747 [0.553089] | 122.029389 [8.469803] | 16.018690 [1.401374] | 62.427078 [5.513610] | 0 |
| Q2_K | 2T | 4.487291 [0.382991] | 222.851625 [17.667730] | 9.485560 [0.923746] | 105.423407 [9.356474] | 3840 |
| Q2_K | 4T | 2.753105 [0.207749] | 363.226314 [28.643523] | 7.482902 [0.585823] | 133.637983 [10.999884] | 7762 |
| Q2_K | 8T | 1.998545 [0.174750] | 500.364036 [41.438536] | 6.777451 [0.426992] | 147.548094 [8.933536] | 8451 |

The table below pairs the two 8T schedules by measurement round. A ratio above one favors the adaptive scheduler. The median of the seven paired ratios can differ from the ratio of the two displayed medians.

| Payload | Linear static/adaptive time | Linear wins | Full static/adaptive time | Full wins |
|---|---:|---:|---:|---:|
| RHT64 E12 L | 1.1502× | 6/7 | 1.0281× | 6/7 |
| RHT64 E15 L | 1.0609× | 5/7 | 1.0292× | 5/7 |

### Concurrent study workloads

28 combinations. One-minute host loads were 15.86 before and 19.01 after timing. [Raw trial totals, per-worker tile counts, order and unrounded quartiles](results/engine_loaded.json).

| Payload | Threads | Linear ms/tok | Linear tok/s | Full ms/tok | Full tok/s | Replays |
|---|---:|---:|---:|---:|---:|---:|
| RHT64 E12 L | 1T | 12.666174 [3.101703] | 78.950439 [16.017574] | 42.288867 [11.475108] | 23.646886 [5.226571] | 0 |
| RHT64 E12 L | 2T | 10.392582 [5.076507] | 96.222483 [42.784421] | 27.709669 [8.772719] | 36.088486 [9.659571] | 4554 |
| RHT64 E12 L | 4T | 6.006947 [1.185586] | 166.473929 [37.661106] | 17.137224 [2.980738] | 58.352507 [8.987213] | 8826 |
| RHT64 E12 L | 8T | 5.634751 [1.891032] | 177.470129 [56.245725] | 16.711023 [5.191631] | 59.840741 [16.305450] | 10048 |
| RHT64 E12 L | 8T static | 18.984142 [70.780875] | 52.675543 [92.950680] | 30.231850 [76.675313] | 33.077698 [37.533735] | 0 |
| RHT64 E15 L | 1T | 15.770412 [3.153553] | 63.409885 [10.722056] | 43.432422 [15.862267] | 23.024275 [6.903295] | 0 |
| RHT64 E15 L | 2T | 9.821866 [7.698393] | 101.813647 [50.460501] | 26.523137 [13.032909] | 37.702931 [13.670736] | 4412 |
| RHT64 E15 L | 4T | 8.209410 [2.571705] | 121.811433 [39.098277] | 24.131314 [7.712137] | 41.439932 [13.883308] | 8435 |
| RHT64 E15 L | 8T | 5.380710 [0.947599] | 185.849071 [37.368118] | 15.560169 [1.473616] | 64.266656 [5.989135] | 11275 |
| RHT64 E15 L | 8T static | 40.156674 [82.858434] | 24.902461 [45.403200] | 53.525106 [88.841801] | 18.682822 [23.927775] | 0 |
| INT2 WS | 1T | 10.164462 [3.740025] | 98.381989 [27.813862] | 36.858895 [14.742755] | 27.130493 [8.846401] | 0 |
| INT2 WS | 2T | 10.120070 [10.822278] | 98.813544 [87.091337] | 34.419105 [25.088321] | 29.053632 [21.207498] | 4184 |
| INT2 WS | 4T | 5.517850 [0.822444] | 181.230016 [23.587080] | 19.972296 [2.751571] | 50.069357 [6.372486] | 10274 |
| INT2 WS | 8T | 4.546802 [2.049664] | 219.934786 [81.913100] | 15.953144 [4.562609] | 62.683569 [17.069109] | 12871 |
| Q2_K | 1T | 22.648812 [9.968923] | 44.152425 [19.774228] | 52.252367 [26.763769] | 19.137889 [10.155713] | 0 |
| Q2_K | 2T | 14.287221 [3.108098] | 69.992616 [15.178691] | 33.934972 [8.642930] | 29.468125 [7.998184] | 4833 |
| Q2_K | 4T | 9.029602 [2.197518] | 110.746846 [23.491318] | 21.516574 [4.469687] | 46.475800 [8.318760] | 10737 |
| Q2_K | 8T | 6.106717 [2.388592] | 163.754104 [66.645126] | 15.512913 [5.569183] | 64.462424 [20.115821] | 14082 |
| RHT64 E12 D | 1T | 15.912331 [4.175447] | 62.844344 [15.297732] | 48.874254 [12.800411] | 20.460670 [4.243832] | 0 |
| RHT64 E12 D | 2T | 9.269946 [1.373162] | 107.875495 [16.847816] | 29.904672 [4.892360] | 33.439591 [5.977761] | 4593 |
| RHT64 E12 D | 4T | 5.545015 [2.218432] | 180.342147 [53.946281] | 20.078363 [4.697949] | 49.804856 [11.316742] | 7867 |
| RHT64 E12 D | 8T | 7.443344 [2.880677] | 134.348213 [55.529161] | 20.682313 [6.308340] | 48.350491 [18.805313] | 10671 |
| RHT64 E12 D | 8T static | 39.013663 [77.353073] | 25.632046 [23.807650] | 52.972315 [77.431469] | 18.877786 [14.542090] | 0 |
| RHT64 E15 D | 1T | 17.271462 [1.945078] | 57.898978 [6.460620] | 46.049316 [8.667517] | 21.715849 [3.620693] | 0 |
| RHT64 E15 D | 2T | 11.271508 [2.168122] | 88.719271 [16.213102] | 30.283893 [3.603662] | 33.020853 [3.832422] | 4654 |
| RHT64 E15 D | 4T | 7.687811 [4.679807] | 130.076033 [54.690371] | 22.128516 [8.669645] | 45.190559 [14.620677] | 9153 |
| RHT64 E15 D | 8T | 4.489189 [4.808934] | 222.757393 [98.307204] | 14.244100 [8.835784] | 70.204504 [23.132872] | 10164 |
| RHT64 E15 D | 8T static | 51.617442 [53.499303] | 19.373296 [15.583340] | 64.234709 [58.588233] | 15.567907 [11.034700] | 0 |

The table below pairs the two 8T schedules by measurement round. A ratio above one favors the adaptive scheduler. The median of the seven paired ratios can differ from the ratio of the two displayed medians.

| Payload | Linear static/adaptive time | Linear wins | Full static/adaptive time | Full wins |
|---|---:|---:|---:|---:|
| RHT64 E12 L | 4.1826× | 5/7 | 2.0495× | 5/7 |
| RHT64 E15 L | 6.3145× | 7/7 | 2.8544× | 7/7 |
| RHT64 E12 D | 5.2104× | 7/7 | 2.5612× | 7/7 |
| RHT64 E15 D | 11.4982× | 7/7 | 4.4760× | 7/7 |

## Checks and scope

The [NumPy oracle](engine.py) decodes all ranks independently and computes FP64 matrix products. Across four RHT checkpoints, two thread counts and three tokens per run, 3,732,480 raw dots, 2,350,080 rotated floats, 2,350,080 activation bytes, 2,880 steps, 1,179,648 logits and 24 argmax IDs matched exactly, including signs of zeros. The two scalar baselines add half those counts. Each trial also reproduces all 14 one-thread logit vectors and greedy choices bit for bit. These are checks on the stated inputs.

A separate [schedule probe](engine_stall.py) holds all seven helpers immediately before their first publication. The leader completes the group and advances. The seven helpers then try to publish the stale outputs. All 28 attempts across the two L and two scalar payloads [lost as required](results/engine_stall.json), with identical traces. No delay hooks run in timed builds.

The [optimized](results/engine.json) and [ASan + UBSan](results/engine_san.json) runs cover both L and the scalar controls at 1T and 8T. D has separate [optimized](results/engine_d.json) and [instrumented](results/engine_d_san.json) receipts. GCC instruments the engine and both kernel objects. Leak detection is disabled for the Python process. ThreadSanitizer was not used. All [eight compiled engine mutants](results/engine_mutants.json) were rejected. The publication mutant simulates a lost tile by giving the compare-and-exchange an incorrect expected value. The tile coverage mutant omits the last GEMV row of each E8 tile.
