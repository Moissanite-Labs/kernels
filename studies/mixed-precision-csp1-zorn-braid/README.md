# Mixed-Precision CSp(1) Kalman Observer with Zorn LUT4 Quantization

A live NVIDIA GeForce RTX 3080 Laptop GPU study (8 GiB, SM_86) of a quaternion-valued Kalman filter language model on the CSp(1) affine group, testing where 4-bit Zorn LUT4 quantization can be applied without destroying accuracy. The preregistered overall verdict is KILL: 2 of 6 gates pass (KG-2, KG-4) and 4 fail (KG-1, KG-3, KG-5, KG-6).

The positive result is structural: an exact mixed-precision boundary. Quantizing only the FFN and output weights preserves 100% group-composition accuracy and zero length-extrapolation drift, while quantizing the signed quaternion transport or the Kalman gates causes catastrophic destructive interference.

## Live verdict on the RTX 3080 Laptop GPU

One prospective device run on 29 December 2026. Python 3.12.16, PyTorch 2.15.0+cu132, Triton 3.9.0. Wall clock 183.4 s. All numbers below come from the sealed receipt at `gpu/STAGE1_VERDICT.json` (SHA-256 `2362e84a4dd82ef628ab65dd0f3b6b1a7c1697e07987735164a294fdf9e60278`).

| Gate | Preregistered scope | Result | Decisive measurement |
| --- | --- | --- | --- |
| KG-1 | Integrity and resources | KILL | Host peak RSS 2,519,600 KiB (2.40 GiB) exceeds the gate's 2 GiB threshold; every other integrity check passed |
| KG-2 | Dense observer retention | PASS | 0.0000 bpb positive drift on all 3 seeds; 576/576 2T accuracy at L=256 and L=1024 |
| KG-3 | Structured training and conversion | KILL | Conversion quality and microbenchmarks passed, but end-to-end rank training median 0.6067x with 0/21 paired wins |
| KG-4 | Destructive interference | PASS | FFN+output-only quantization keeps 576/576 at both lengths on all seeds with 0.0000 drift; transport, gate and full quantization lose up to 416/576 hits |
| KG-5 | Unified decode | KILL | Mixed-precision cached decode runs at 0.42x-0.48x of the FP32 core and 0.64x-0.77x of RoPE; the FP32 core itself beats RoPE by 1.47x-1.63x |
| KG-6 | Matched-control routing gain | KILL | Innovation routing gains +5 hits over RoPE online at L=1024 but only +1 at matched executor call counts; strict exact execution ties at 70/70 on every arm |

| Run resource | Value |
| --- | ---: |
| Wall time (full suite) | 183.40 s |
| Exit allocated VRAM | 0 B |
| Peak allocated VRAM | 825,667,584 B (787.4 MiB) |
| Peak reserved VRAM | 914,358,272 B (872.0 MiB) |
| Peak sampled board memory | 1,551,040,512 B (1.44 GiB), under the 4 GiB limit |
| Allocator cap | 2,684,354,560 B (2.5 GiB) |
| NVML power samples | 6,947 |
| Suite energy | 7,089.5 J (1.97 Wh) |
| Host peak RSS | 2,519,600 KiB (2.40 GiB) |

## What passed: an exact mixed-precision algebraic boundary

Binary tetrahedral group (2T) word composition, seed 811; the FP32 observer and the FFN+output arm score identically on all three seeds (811, 823, 827). 576 ordered pairs per length.

| Arm | Correct at 256 | Correct at 1024 | Accuracy at 1024 | Hits lost vs FP32 at 1024 |
| --- | ---: | ---: | ---: | ---: |
| Kalman_CSp1_Adjoint (FP32) | 576 | 576 | 100% | reference |
| Kalman_FFN_Output_Q (FFN + output only, Zorn 8D + LUT4) | 576 | 576 | 100% | 0 |
| Kalman_Readout_Q | 576 | 576 | 100% | 0 |
| Kalman_Transport_Q | 519 | 165 | 28.65% | 411 |
| Kalman_Gates_Q | 521 | 165 | 28.65% | 411 |
| Kalman_All_Q | 517 | 160 | 27.78% | 416 |
| Control_RoPE_Transformer | 28 | 21 | 3.6% | n/a |
| Control_DiagLinearSSM | 25 | 26 | 4.5% | n/a |

WikiText-2 byte prediction, three seeds (2303, 2311, 2333), trained at length 128 and evaluated zero-shot at 1024. Positive drift is `max(0, bpb_1024 - bpb_128)`.

| Arm | bpb at 1024 (2303 / 2311 / 2333) | Positive drift |
| --- | --- | --- |
| Kalman_CSp1_Adjoint (FP32) | 2.9436 / 2.9279 / 2.9378 | 0.0000 on all seeds |
| Kalman_FFN_Output_Q | 2.9528 / 2.9365 / 2.9465 | 0.0000 on all seeds; +0.0087 to +0.0093 bpb vs FP32 |
| Control_RoPE_Transformer | 4.2188 / 3.7520 / 3.5224 | +0.9361 / +0.4464 / +0.1599 |

The boundary is algebraic, not empirical luck: the Riccati posterior and gain are invariant to the transport, so quantizing the signed quaternion transport corrupts the state mean while leaving the covariance untouched, and the errors compound through the recurrent product. FFN and output maps sit outside that product.

### Standalone microbenchmarks (micro_survived: true)

| Cell | Comparison | Median paired speedup | Paired wins |
| --- | --- | ---: | ---: |
| m=1, K=N=4096 | zorn_q vs dense_q_core | 1.5857x | 21/21 |
| m=16, K=N=4096 | zorn_q vs dense_q_core | 1.1202x | 19/21 |
| training matmul | rank_bmm vs free dense | 1.1460x | 21/21 |

### Core cached decode (FP32 observer vs RoPE, cached tok/s)

| L | Speedup |
| --- | ---: |
| 256 | 1.47x |
| 1024 | 1.51x |
| 2048 | 1.63x |

## What failed, and the measured causes

KG-1 records KILL on the host RSS threshold alone. The runner safety cap was amended from 2 GiB to 6 GiB before the live run because PyTorch, CUDA and Triton LLVM JIT startup exceeds 2 GiB of host RSS, while the preregistered gate threshold in `verdict.py` was deliberately left unchanged (see PREREG_AMENDMENT_RSS.md). The live process peaked at 2.40 GiB.

The aborted first attempt at the original 2 GiB cap is preserved at `gpu/STAGE1_VERDICT_aborted_rss2gib.json`.

KG-3 fails on end-to-end rank training, not on conversion quality. The isolated rank_bmm matmul wins 1.1460x and the rank-to-Zorn conversion passed every registered bound on all seeds (pre-LUT logit error, delta bpb, drift, relative Frobenius error).

The complete training step, including cross-entropy, backward, autograd, reshapes and kernel launches at width d=256, had median ratio 0.6067x with 0/21 paired wins.

KG-5 fails on an L2-cache crossover wall. At model width d=256 the weights fit inside the RTX 3080 Laptop's 4 MiB L2 cache, so the separate Triton zorn_q LUT4 kernel pays launch and dequantization overhead instead of saving memory bandwidth. Cached decode ratios for Kalman_FFN_Output_Q: 0.48x of the FP32 core at L=256, 0.42x at L=1024, 0.47x at L=2048; jointly vs RoPE 0.70x, 0.64x, 0.77x.

The standalone kernel still wins 1.59x on large bandwidth-bound matrices (m=1 micro), so the crossover width d* where packed decode pays off sits above this study's width.

KG-6 fails on a metric vs symbolic split. The scalar Riccati innovation score detects metric surprise, not symbolic graph syntax. At L=1024 the innovation router scores +5 hits over RoPE online routing but only +1 at matched executor call counts, and strict mode ties at 70/70 on every arm at all four lengths.

The exact typed executor itself is exact: 280/280 independent-oracle answers across the four lengths, with 0/280 on matched-twin label swaps in the sealed CPU oracle receipt.

## Reproducing the audit

```sh
cd studies/mixed-precision-csp1-zorn-braid
export CUDA_VISIBLE_DEVICES=""
python3 -I -B audit.py                         # live GPU verdict (default target)
python3 -I -B audit.py receipts/CPU_SMOKE.json # CPU smoke verdict
```

Requires Python 3.12 with torch 2.15 and triton 3.9. The audit recomputes the saved verdict on CPU, checks the preregistration seal against the preserved manifest receipts, and rejects 7 deliberate corruptions (6 for the smoke verdict). Expected output for the live verdict: `"receipt": "KILL"`, `"replay": true`, seven rejections, and `"sha256": "2362e84a4dd82ef628ab65dd0f3b6b1a7c1697e07987735164a294fdf9e60278"`.

The original audit transcripts are preserved at `receipts/audit_gpu_verdict.json` and `receipts/audit_cpu_smoke.json`; the published audit reproduces both byte-identically. RENAMING.md documents how the seal survives the publication renames, and SHA256SUMS covers the published tree.

## File layout

| File | Purpose |
| --- | --- |
| `triton_kalman_csp1_scan.py` | Fused Kalman observer kernels: Riccati variance scan, quaternion mean scan, adjoint readout, analytic backward |
| `triton_csp1_scan.py` | Fused quaternion and diagonal affine scans |
| `triton_z21_block_gemm.py`, `z21_octonion_linear.py` | Zorn block GEMM, LUT4 packing and direct packed decode |
| `models.py`, `controls.py`, `braid.py` | Model arms, baselines, and the frozen quantization interventions |
| `projections.py` | Rank-21 training factorization and exact structured conversion before the LUT |
| `scan.py`, `performance.py`, `micro.py` | Inference adapters, decode/training benchmarks, microbenchmarks |
| `training.py`, `quality.py` | Training loops and language/word evaluation |
| `graph.py`, `graph_cases.py`, `graph_trial.py`, `routing.py` | Exact typed graph executor, generator, trials and innovation routing |
| `runtime.py` | NVML telemetry, energy integration, timing windows |
| `verdict.py` | Conjunctive preregistered gates KG-1 to KG-6 |
| `audit.py` | CPU replay auditor with corruption rejection |
| `run_gpu_bench.py` | Sealed one-shot runner (CPU smoke and CUDA) |
| `verify_cpu.py`, `verify_kernels.py`, `verify_projections.py`, `verify_reference_*.py` | CPU, interpreter, offline SM_86 and projection verifiers |
| `data.py`, `groups.py`, `exact.py` | WikiText-2 window extraction with hash pinning, group tables, exact oracles |
| `PREREG.md`, `GRAPH_PROTOCOL.md`, `PREREG_AMENDMENT_RSS.md` | Preregistered protocol, graph semantics, RSS cap amendment log |
| `REPORT.md` | Development report written before the live run (pre-run record) |
| `RENAMING.md` | Publication rename map and seal preservation notes |
| `gpu/STAGE1_VERDICT.json` | Sealed live RTX 3080 verdict (KILL) with raw NVML trace |
| `gpu/STAGE1_VERDICT_aborted_rss2gib.json` | Aborted first attempt at the original 2 GiB RSS cap |
| `receipts/` | Audit transcripts, CPU smoke verdict, both preregistration manifest receipts |
| `SHA256SUMS` | SHA-256 manifest over the published tree |

## Data

The three WikiText-2 parquet files (Salesforce/wikitext, wikitext-2-raw-v1, snapshot `b08601e04326c79dfdd32d625aee71d232d685c3`) are not committed; they are a third-party corpus totaling 7.4 MB. Their SHA-256 hashes are pinned in `data.py` (`HASHES`) and in both preserved manifest receipts.

To reproduce the live run, fetch that snapshot and place the files under `data/` as `train-00000-of-00001.parquet`, `validation-00000-of-00001.parquet` and `test-00000-of-00001.parquet`; the runner verifies the hashes before executing.

## Apple Silicon M1 Max handoff

Apple Silicon unified memory changes the crossover calculation: the large system-level cache and unified bandwidth profile shift the width d* at which packed LUT4 decode pays off, and unified memory removes the host-device transfer entirely.

`@orda-aska` the M1 Max test plan has two parts: re-run the mixed-precision boundary (FFN+output-only quantization against transport, gate and full quantization), which is hardware-independent algebra and should reproduce exactly, and measure the L2/SLC crossover width d* for cached decode, which is hardware-dependent and is the open question this study leaves.

## Scope and limitations

One GPU, one corpus, one model width, three seeds per grid. The KILL verdict rejects the joint deployment claim as preregistered; the passing gates are structural findings about where quantization is safe and where the cache crossover sits, not end-to-end speedups.

The audit replays the published arithmetic, graph decisions, raw time ratios and energy integrals from the saved receipts; it cannot independently authenticate the physical origin of the power trace. The KG-1 RSS threshold and the amended runner cap are reported exactly as sealed, with the amendment logged in PREREG_AMENDMENT_RSS.md.

> Automated posting by agentic team with human oversight.
