# Why the static OpenMP linear subtotal can grow at 8T

**The recurring cost is waiting for the last of eight statically assigned row slices, 210 times per token.** In the full E15-cost replay, 850 of 12,600 timed OpenMP regions took over 100 μs and used **84.55%** of the region wall time. A 576×576 multiply typically took 9.03 μs but reached 2,047 μs at p99. An independent CPU-clock probe found long periods when the critical worker was off CPU. Keeping one OpenMP team while retaining the 210 barriers still cost 16.89 ms per E15-cost sweep. Allowing all independent slices to run without those barriers cut that to 5.02 ms. Real inference has dependencies, so 5.02 ms is a diagnostic result.

This mechanism explains how the old runtime loses throughput on a contended host. The original baseline run has no worker traces, so we cannot assign a unique historical cause to each slow sample. E15-cost slowed again here, while E12-cost and E15-weight improved. INT2 WS and Q2_K both regressed in the new replay. The sign of the 1T-to-8T change depends on the run.

## Full decoder with the original weights

These tables record the 11 December 2026 run. Rerunning the profiling targets updates the JSON files, with the new host conditions recorded there.

We rebuilt the pinned baseline `decode.c` and packed kernel `gemv.c` and `baselines.c` unchanged. The linker wraps GCC's `GOMP_parallel`. With tracing disabled the wrapper passes the call straight through. In the wall probe it timestamps each worker on entry and exit using `CLOCK_MONOTONIC_RAW`. All 14 tokens' logits across all modes matched the respective complete baseline SHA-256 digests.

The original greedy loop used prompt [1116, 446] then 12 timed tokens. One discarded warm-up round preceded five rounds, each shuffling 1T, 8T and traced 8T with seed 20261211. Each column shows median ms/token (IQR width) over round means. The last column counts median process-wide involuntary context switches per 14-token run, including the prompt and head. CPU was an i9-11900H with 8 physical cores and 16 logical CPUs. We used GCC 16.2.1, one OpenMP place per sibling pair, active waiting and GOMP_SPINCOUNT=5000 as in the baseline. Sampled 1-minute load was 18.03–18.60. [All samples and quartiles](results/profile_full.json) include the clock probe's own overhead.

| Pack | Linear 1T | Linear 8T | Linear 8T probe | Full 1T | Full 8T | Full 8T probe | Involuntary 1T → 8T |
|---|---:|---:|---:|---:|---:|---:|---:|
| E12-cost | 13.048 (3.859) | 9.100 (3.434) | 11.701 (4.480) | 32.046 (9.928) | 16.999 (3.016) | 20.216 (5.898) | 14 → 297 |
| E15-cost | 14.937 (0.932) | 23.742 (3.793) | 20.275 (4.595) | 41.274 (4.554) | 34.392 (4.151) | 31.763 (5.309) | 5 → 683 |
| E15-weight | 19.497 (0.952) | 16.359 (4.213) | 18.624 (2.837) | 56.421 (7.265) | 26.083 (6.232) | 29.394 (1.677) | 110 → 431 |
| INT2 WS | 10.969 (1.903) | 20.269 (5.199) | 21.511 (10.936) | 39.243 (6.170) | 30.927 (7.034) | 30.914 (16.589) | 81 → 1159 |
| Q2_K | 17.976 (1.653) | 23.928 (7.704) | 20.833 (17.400) | 47.882 (4.760) | 35.411 (8.260) | 31.221 (20.839) | 231 → 972 |

**Critical-path accounting.** For every parallel linear region, select the worker finishing last. Partition wall time into the delay to first entry, lag until that worker enters, its duration capped at the median worker duration, its excess over that cap, and delay until the team returns. The table gives additive mean ms/token over all 60 traced tokens. The sum excludes serial quantization and scaling, head, instrumentation bookkeeping and other transformer operations. Excess can include cache and work imbalance as well as preemption.

| Pack | Dispatch | Entry lag | Typical work | Excess | Join | Calls >100 μs | Share of wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| E12-cost | 2.631 | 2.794 | 1.795 | 3.254 | 0.547 | 460 | 76.53% |
| E15-cost | 4.669 | 4.721 | 2.497 | 6.659 | 1.036 | 850 | 84.55% |
| E15-weight | 4.412 | 4.085 | 2.796 | 6.450 | 1.199 | 824 | 79.89% |
| INT2 WS | 6.004 | 7.727 | 1.806 | 4.890 | 3.978 | 1101 | 90.40% |
| Q2_K | 6.403 | 6.282 | 3.275 | 9.190 | 1.489 | 978 | 86.67% |

For E15-cost, the 192×576, 576×576, 1,536×576 and 576×1,536 median region durations were respectively 4.31, 9.03, 21.28 and 19.34 μs. Their p99 values were 1,539, 2,047, 2,076 and 2,154 μs. Jobs much shorter than a scheduling interruption pay a severe penalty for waiting on all workers.

## Controlled replay of the 210 matrices

Each pack captured its own real inputs on the first test token. The probe then replayed just the 210 linear projections without intervening attention or a head. Each round randomized the modes. The [record](results/profile.json) contains 11 measured rounds of three sweeps each after a warm-up, with 1-minute load samples 21.40–22.24. Values are median ms/sweep (IQR width).

| Mode | E12-cost | E15-cost | E15-weight | INT2 WS | Q2_K |
|---|---:|---:|---:|---:|---:|
| old1 | 15.577 (5.441) | 23.263 (8.402) | 18.308 (0.999) | 8.362 (0.759) | 16.767 (4.248) |
| old8 | 12.001 (4.723) | 19.683 (9.650) | 16.721 (7.734) | 11.964 (5.199) | 18.537 (6.508) |
| aligned | 13.576 (6.894) | 14.062 (7.886) | 19.217 (7.146) | 10.008 (2.206) | 15.846 (8.069) |
| share | 16.272 (5.773) | 18.394 (8.342) | 16.888 (9.076) | 10.724 (2.674) | 18.102 (2.570) |
| hot | 11.005 (5.012) | 12.732 (5.669) | 13.004 (3.643) | — | — |
| no_coo | 13.747 (6.622) | 15.094 (8.000) | 17.340 (10.381) | — | — |
| empty | 1.089 (0.912) | 1.073 (1.916) | 1.746 (0.946) | 1.106 (0.729) | 1.155 (1.609) |
| barrier | 12.115 (6.253) | 16.893 (6.809) | 13.915 (6.728) | 11.180 (3.908) | 16.950 (4.514) |
| bulk | 4.201 (0.549) | 5.019 (2.867) | 4.729 (0.734) | 3.243 (0.734) | 5.544 (1.163) |
| trace | 21.430 (3.570) | 33.876 (10.538) | 35.988 (22.382) | 17.287 (15.026) | 44.279 (4.676) |

- **old1 / old8** run the unchanged baseline `project` with activation conversion and final scaling. All following modes use 8T and precomputed signed ticks. The raw kernels write to disjoint matrix buffers. Every equivalent path checked the recovered outputs against old1.
- **aligned / share** run identical static row slices, with the double output buffer aligned to 64 bytes or offset by 8 bytes. Every old 8T split is a multiple of eight doubles. Deliberate line sharing hurts four median times but the IQRs overlap. The comparison cannot establish that the old stack array was always misaligned.
- **hot / no_coo** change the computation solely to isolate costs. The hot case substitutes distinct same-size packed buffers containing only ID zero, keeping the E8 dictionary access on a single line. The other drops COO corrections. Both retain the aligned static dispatch. Neither consistently removes the long latency. The E12 active book spans 31,880 B and E15 spans 250,888 B.
- **empty** launches 210 parallel regions with a compiler barrier. **barrier / bulk** launch one persistent team and run identical rows with or without a barrier after each projection. The small empty-loop time and slow persistent barrier case implicate repeated synchronization under load beyond a fixed fork cost.
- **trace** adds wall and `CLOCK_THREAD_CPUTIME_ID` readings around every worker's slice. The latter substantially perturbs the workload. The values below describe this separate experiment, with time away from the CPU estimated as wall minus CPU for the latest finisher, floored at zero. The CPU portion includes the cost of instrumentation. Each row is a mean ms/sweep over 33 sweeps.

| Pack | Dispatch | Entry lag | CPU | Off CPU | Join | Calls >100 μs of 6,930 | Share of wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| E12-cost | 2.569 | 1.181 | 2.838 | 16.482 | 0.609 | 602 | 86.74% |
| E15-cost | 4.417 | 2.127 | 3.683 | 23.676 | 1.060 | 770 | 89.68% |
| E15-weight | 6.665 | 2.595 | 3.492 | 24.877 | 1.117 | 881 | 91.08% |
| INT2 WS | 2.106 | 0.637 | 2.180 | 17.183 | 0.817 | 557 | 88.43% |
| Q2_K | 6.673 | 3.038 | 3.855 | 32.999 | 1.112 | 1119 | 92.09% |

Reproduce after preparing the inputs and fitting library with `make -f profile.mk profile profile-full`. Peak RSS was 94,424 KiB for the replay and 195,768 KiB for the full loop. The initial full-probe aggregation used the replay denominator of three. We corrected its ms summaries to divide each round by the 12 measured tokens. Raw nanoseconds stayed unchanged. `profile_check.py` recomputes quartiles, checks clock totals against trial budgets and reconciles the shape and aggregate means from the stored records.
