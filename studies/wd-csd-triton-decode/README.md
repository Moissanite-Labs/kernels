# WD-CSD: Certified KV-Cache Pruning and Adaptive `sm_86` Triton Decode

WD-CSD (Whitened-Dual Cauchy-Schwarz Decode) speeds up long-context attention decoding without missing rare high-score tokens. An offline inverse matrix pair `(L_q, L_k_inv)` (`L_q L_k_inv = I`) preserves every dot product while shrinking within-cluster bounds, letting a fused Triton kernel skip negligible clusters under `p_drop <= N exp(-m)`.

The operator theorems (congruence, non-commuting SPD Kubo-Ando optimality `M* = Sigma_Q^{-1} # Sigma_{K|C}`, RoPE `SO(2)` centralizers, Post-QK-Norm gain folding, `b_k` decoupling, and inverse-residual bounds) are machine-checked in pure-Init Lean 4.36.0 (`46` theorems, `0` sorry, `leanchecker --fresh` pass) in https://github.com/Foundation-0/definition/pull/20.

## Live RTX 3080 (`sm_86`) Three-Stage Progression (`v1 -> v2 -> v3`)

All measurements ran on a single RTX 3080 Laptop GPU (`8 GiB`, `sm_86`, PyTorch `2.15.0+cu132`, Triton `3.9.0`, `100 Hz` NVML energy counter, post-teardown `EXIT_VRAM_MIB = 1.06`, `teardown_allocated_bytes = 0`). Every run passed independent FP64 interval, compact-ID, and softmax mass audits with `0` bound violations.

1. **`v1 -> v2` (Screen DRAM cut `15.8x`):** In `v1`, `G=4` query heads per KV group launched separate unpipelined CTAs (`num_stages=1`), reading FP32 centers and boxes four times (`134.2 MB`, `~1474 us` = `83%` of total). Grouping `G` query heads per KV CTA with BF16 centers and ball-only bounds cut `128K` screen DRAM to `8.5 MB` and screen time `12.8x` (`114 us`).

2. **`v2 -> v3` (Straggler-head tail cut):** Telemetry exposed `19.7x` to `40.9x` head skew (`64K`: `2/43/1759`, `128K`: `2/154/3036`, `Dory L5`: `1/51/252`), leaving `40/48` SMs idle under static `split_k=8` (`gather = 1046 us`). `v3` uses zero-host-sync adaptive split-K (`min(64, max(1, ceil(active_count(h)/16)))`) in contiguous chunks so stragglers saturate all `48` SMs.

| Workload (`B=1, D=128, Bc=32, margin=20`) | Dense Flash GQA (`us` / `mJ`) | `v1` INT8 (`us` / speedup) | `v2` INT8 (`us` / speedup) | `v3` BF16 (`us` / speedup / `mJ`) | `v3` INT8 (`us` / speedup / `mJ`) | `v3` INT8 Energy Delta | Pruned (Act min/med/max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `8K` passkey (`32/8`) | `123.6` / `10.25` | `155.9` (`0.865x`) | `118.3` (`1.143x`) | `94.6` (`1.306x`, `7.37`) | `90.9` (`1.359x`, `6.95`) | `-32.2%` (`1.47x` tok/J) | `81.8%` (`2/20/253`) |
| `32K` passkey (`32/8`) | `395.2` / `32.68` | `395.2` (`1.000x`) | `270.5` (`1.462x`) | `218.6` (`1.808x`, `17.47`) | `160.7` (`2.459x`, `13.40`) | `-59.0%` (`2.44x` tok/J) | `87.5%` (`1/25/719`) |
| `64K` passkey (`32/8`) | `758.8` / `62.47` | `835.8` (`0.912x`) | `597.1` (`1.278x`) | `443.6` (`1.711x`, `38.23`) | `284.9` (`2.664x`, `23.82`) | `-61.9%` (`2.62x` tok/J) | `87.5%` (`2/43/1759`) |
| `128K` passkey (`32/8`) | `1509.0` / `137.71` | `1625.7` (`0.933x`) | `1157.3` (`1.312x`) | `809.5` (`1.864x`, `67.63`) | `542.4` (`2.782x`, `45.61`) | `-66.9%` (`3.02x` tok/J) | `88.1%` (`2/154/3036`) |
| `Dory-2.0-4B` L5 (`8K`, `24/8`) | `123.8` / `10.60` | `149.1` (`0.824x`) | `110.7` (`1.123x`) | `112.3` (`1.102x`, `9.27`) | `92.8` (`1.334x`, `7.23`) | `-31.8%` (`1.47x` tok/J) | `64.8%` (`1/51/252`) |

At `128K` INT8, `v3` stage medians are `screen = 106.5 us`, `compact = 20.5 us`, `gather = 425.0 us`, and `reduce = 11.3 us`, with exact FP64 pruning error `0.0`. On `Dory-2.0-4B` L5 (`8K`), the offline Kubo-Ando fold maintains pre-fold FP64 dot error `<= 8.88e-15` (`inv_res = 1.05e-15`, `cond_L = 4.795`).

## Files in This Study

| File | Role |
|---|---|
| `fused_wd_csd_decode.py` | `v1` baseline certified Triton decode kernel (`89/89` `sm_86` cubins, `0` spills) |
| `fused_wd_csd_decode_v2.py` | `v2` GQA-grouped split-C BF16-metadata decode engine (`36/36` cubins, `0` spills) |
| `fused_wd_csd_decode_v3.py` | `v3` adaptive per-head split-K decode engine (`40/40` cubins, `0` spills) |
| `wd_csd_calibrator.py` | Regularized Kubo-Ando calibrator with `max_cond=16` and FP64 `inv_res` guard |
| `DESIGN_AND_BOUNDS.md` | FP32 error envelope, softmax mass certificate, and memory roofline derivations |
| `test_wd_csd_decode_v2_cpu.py` | Offline `sm_86` `ptxas` zero-spill check + `TRITON_INTERPRET=1` soundness (`v2`) |
| `test_wd_csd_decode_v3_cpu.py` | Offline `sm_86` `ptxas` zero-spill check + `64x` straggler soundness (`v3`) |
| `test_wd_csd_decode_cpu.py`, `offline_sm86.py`, `roofline.py` | `v1` CPU soundness, offline `sm_86` compiler gate, and roofline calculator |
| `bench_wd_csd_decode_gpu.py` | Single-GPU `sm_86` benchmark (`--engine v1|v2|v3`, `--dory-l5`, `100 Hz` NVML) |
| `GPU_BENCH_RESULTS*.json` | Raw live RTX 3080 telemetry traces for `v1`, `v2`, and `v3` (`results_json` paths sanitized) |

## CPU Verification Commands

All tests execute strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) with zero bare `assert` statements and zero GPU allocation:

```bash
CUDA_VISIBLE_DEVICES="" python3 -I -B test_wd_csd_decode_v2_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B test_wd_csd_decode_v3_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B bench_wd_csd_decode_gpu.py --dry-run --dory-l5
sha256sum -c --strict SHA256SUMS
```

## Scope and Limits

Synthetic passkey workloads (`8K` to `128K`) measure already-transformed correlated clusters; real-checkpoint measurements cover `Dory-2.0-4B-BF16` Layer 5 (`8K`, `24/8` GQA) on clustered normalized embeddings. All screening and score dots run in FP32 (`enable_fp_fusion=False`, zero reduced-precision PTX); `decode` returns FP32 by default.
