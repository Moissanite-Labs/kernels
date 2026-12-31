# Fused single-kernel CUDA NL5 router

This study moves the whole NL5 memory router into one CUDA kernel, `nl5.cu`. The router reads the hidden states of a frozen byte-level language model and decides when to write a fact into an external memory table, when to query that table, and which words play which roles in a relation. The core model's 2,240,256 parameters are never updated.

The router adds 19,689 FP32 parameters (78,756 bytes), so the core grows by 0 bytes. One 256-thread block owns each sequence and holds all persistent state. The kernel keeps a seven-state ring, accumulates up to seven letters per word, and tracks the latest 24 word starts inside a 96-byte clause window.

The learned projection, local and contrast layers, role pairing, and event head run only at clause terminators. The kernel applies FIFO writes, reverse-order relation traversal, and pending copy scores on the device, with no host decisions or device synchronizations inside the captured graph.

The inference path receives no entity lists, relation dictionaries, templates, regular expressions, or gold offsets. All lexical input comes from frozen activations.

## Key results

The gate-qualified arm is the fused NL5 head with the three original FP32 router heads. All six quality and parity gates pass, and the fused kernel wins all 15 strict serving comparisons (three seeds at each of five batch sizes) against both the attention baseline A and the bare core C.

| Batch | A tok/s | bare C tok/s | NL5 unfused tok/s | NL5 fused tok/s | fused vs A | fused peak MiB | A peak MiB | fused tok/J | A tok/J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2,689.5 | 4,020.0 | 1,512.6 | 3,905.9 | 1.45x | 12.35 | 44.13 | 84.19 | 41.14 |
| 8 | 7,311.6 | 26,183.1 | 10,451.9 | 25,418.0 | 3.48x | 13.85 | 269.46 | 564.93 | 92.22 |
| 32 | 5,519.6 | 104,571.6 | 36,629.2 | 101,519.1 | 18.39x | 19.01 | 1,041.99 | 2,049.82 | 69.12 |
| 64 | 5,604.9 | 200,558.6 | 63,396.4 | 192,837.8 | 34.41x | 25.90 | 2,072.04 | 3,460.89 | 70.10 |
| 128 | 5,941.9 | 330,047.3 | 96,994.1 | 317,083.1 | 53.36x | 39.83 | 4,132.27 | 5,131.63 | 74.54 |

At batch 1 the fused kernel adds 7.27 microseconds per step over the bare core and runs 2.58x faster than the contemporaneous unfused implementation. Measured on one RTX 3080 Laptop GPU with TF32 off, pooled over seeds 24017, 24043 and 24089.

Decision parity is exact on the measured streams. There are 0 differences in 22,368 greedy, copy and action positions per channel, 0 in 699 initial spans, 0 in 7,680 two-channel probe positions, and 0 in 315 cross-batch shared rows. Streaming matches too: 0 copy or action differences across 2,654,964 positions.

On the long-horizon stress tests the fused head answers 1,093 of 1,152 sixteen-kilobyte prompts (94.88%) and 1,058 of 1,152 thirty-two-kilobyte prompts (91.84%). A and the bare core score 0 on both lengths.

## The three arms

### Gate-qualified NL5

The fused single-kernel head described above. Six of six gates pass, 15 of 15 strict serving wins, zero decision parity differences.

### Exploratory NL5-cal

A calibration recipe that cuts WikiText-2 test spurious writes from 664 to 1 and lifts long-horizon accuracy. It misses the per-cell floor on the 8K passive cell (690 of 768 against a required 692) and bundles two recipe changes. Reported as exploratory, not gate-qualified. See `CALIBRATION.md`.

### Pre-cast BF16 diagnostic

Caching BF16 copies of frozen affine weights (4.34 MB) drops GPU step time from 246.2 to 183.8 microseconds at batch 1 and from 384.6 to 312.1 at batch 128, with byte-identical outputs in all six comparisons. A diagnostic only; no serving arm used it.

## Verification

`verify_fused_nl5_cuda_kernel.py` is a pure standard-library CPU verifier. It checks the sealed SHA-256 manifest, CSV and JSON arithmetic consistency, the 15/15 serving win counts, and speedup, memory and energy derivations. It also checks zero parity counts and the 2K/4K/8K/16K/32K accuracy sums.

Further checks cover split SHA-256 distinctness, the 19,689-parameter kernel layout, and static source scans for hardcoded lexicons or gold offsets.

`mutate_fused_nl5_cuda_kernel.py` injects 36 deterministic faults into a temporary copy and confirms a 100% kill rate. See `REPRODUCE.md`.

The CPU verifier checks recorded evidence; it does not perform neural inference. Full GPU re-execution requires an NVIDIA GPU with an sm_89 or newer CUDA toolchain. Model weights and raw dumps are not distributed with this study.

## Related study

This kernel fuses the router studied unfused in the prior multiscale equilibrium router study, reference #96 in this repository.
