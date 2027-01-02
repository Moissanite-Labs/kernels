# Widened 3x64-Bit Triton OSD-CS: Non-Cayley O(13,3) [[288,12,<=18]] vs Abelian Two-Gross [[288,12,18]] qLDPC + 128M-Token Flat-VRAM Cuckoo + 64-Layer ECC + 2.1M-Param Gated-Expander

Live single-GPU (8 GiB laptop) + exact CPU-verification study across four pillars: a 25.5M-shot quantum LDPC code showdown, a 128M-token sub-900 MiB streaming memory system, a 64-layer N=4096 RNS error-correction stack, and a parameter-matched 2.1M gated-expander language-model ablation.

## Disclosures

- **UNCONTROLLED_LAPTOP_NOT_CLAIMED**: All GPU measurements were taken on an uncontrolled laptop environment. No controlled-datacenter or production-hardware claims are made.
- **WEIGHTS=0**: Zero model weight checkpoints (`.pt`, `.bin`, `.safetensors`, `.npy`, `.npz`) are included. All results are recomputable from the included source and JSON artifact.
- **0 B GPU teardown**: `vram_after_bytes == 0` confirmed in `results.json`. All GPU memory was released after the run.

## Files

| File | Description |
|---|---|
| `triton_o13_3_288_128m_cuckoo_64l_ecc.py` | Live GPU (Triton) experiment source: 3x64-bit OSD-CS qLDPC decoder, 128M-token streaming Cuckoo cache, 64-layer RNS ECC, 2.1M-param ablation |
| `verify_o13_3_288_128m_cuckoo_64l_cpu.py` | Standalone pure-stdlib exact CPU verifier (zero numpy/torch/GPU). Reconstructs all algebraic objects from scratch and audits the JSON artifact. |
| `results.json` | Live GPU results artifact audited by the CPU verifier |

## CPU Verification (3-mode, byte-identical)

```
python3 -I -B verify_o13_3_288_128m_cuckoo_64l_cpu.py
python3 -I -O -B verify_o13_3_288_128m_cuckoo_64l_cpu.py
python3 -I -B -W error verify_o13_3_288_128m_cuckoo_64l_cpu.py
```

All three modes exit 0 with 0 bytes stderr and byte-identical stdout:
SHA-256 = `01b2f286ce4b643ca41607927fe5490c1126e278e843ec517be4d89853e2589d`
Result: **12/12 PASS, 0 FAIL**.

## Pillar 1: 25.5M-Shot Live GPU qLDPC Showdown (Widened 3x64-Bit OSD-CS)

Five pairwise non-isomorphic `w=6, g=6` CSS codes (certified distinct via exact integer Tanner walk invariants `(n, k, Tr((HH^T)^3), Tr((HH^T)^4))`):

| Code | 6-cycles/row | Tr(H^4) | p=.02 XZ | p=.03 XZ | p=.03 indep |
|---|---:|---:|---:|---:|---:|
| Non-Cayley O(13,3) Z_6xZ_6 [[288,12,<=18]] | 3 | 681,120 | **8.40e-5** | **4.07e-4** | **2.27e-3** |
| Non-Cayley O(13,3) Z_2xZ_18 [[288,12,<=18]] | 3 | 685,440 | 1.72e-4 | 4.73e-4 | 3.10e-3 |
| Abelian IBM Two-Gross [[288,12,18]] | 6 | 699,840 | 2.60e-4 | 1.06e-3 | 4.49e-3 |
| Non-Cayley O(13,3) [[120,8,12]] | 4 | 304,920 | 3.52e-4 | 1.30e-3 | 8.52e-3 |
| Abelian IBM Gross [[144,12,12]] | 6 | 358,560 | 7.20e-4 | 1.99e-3 | 1.16e-2 |

- **0 CPU/GPU parity mismatches** on OSD-0 and OSD-CS at n=288, m=144 across all 25,500,000 shots.
- Non-Cayley O(13,3) Z_6xZ_6 beats Abelian Two-Gross by **3.10x** at p=0.02 XZ, **2.60x** at p=0.03 XZ, **1.98x** at p=0.03 independent, and on Raw-BP.
- **Honest 5-Round Phenomenological H_5D crossover**: both O(13,3) and Two-Gross achieve 0/800,000 at p=0.005..0.01 and beat Naive by 11,570x / 57,376x at p=0.015. However, IBM Two-Gross edges H_5D by **5.0x** at p=0.015 (5.00e-6 vs 2.50e-5) and **2.73x** at p=0.02 (5.50e-5 vs 1.50e-4), showing temporal measurement-error loops dilute the spatial 6-cycle advantage. Z_6xZ_6 outperforms Z_2xZ_18 across all regimes.

## Pillar 2A: Live 128M-Token (134,217,728) Flat Sub-900 MiB VRAM Streaming + Sharded 4-Way XOR-Cuckoo Epoch-FP CRT8

| Context T | Peak VRAM | Throughput | O(T) KV (FP16) | O(T^2) ALiBi Mask (FP16) |
|---|---:|---:|---:|---:|
| 65,536 (64K) | 829.6 MiB | 180,429 tok/s | 0.88 GiB | 128.00 GiB (OOM) |
| 134,217,728 (128M) | **829.8 MiB** (+0.2 MiB) | 178,404 tok/s | **1,792 GiB (1.75 TiB)** | **512.00 PiB** (OOM) |

- **+0.2 MiB** VRAM delta across **2048x** T scaling (64K to 128M).
- **256/256** 3-generation needles recovered over >79.5M token span (0 ghosts).
- **K=2M birthday cliff shattered**: 1-way epoch-FP drops to **3.63%** at 16 MiB (100% load); 4-way XOR-Cuckoo at identical 16 MiB recovers **88.78%** (99.82% at K=1.57M); at 32 MiB reaches **100.0%** at K=2M. Honest K=6M LRU overload cliff: 33.02%.

## Pillar 2B: Live 64-Layer N=4096 RNS ECC (192 GEMMs, lossless int16)

- **7.44x** tighter than FP64 (27,307.99 ms vs 203,048.78 ms for 192 chained fwd+bwd GEMMs).
- **9,216 / 9,216** injected SDCs corrected: unprotected error **7.53e+21 -> 0.0**.

## Pillar 3: Parameter-Matched 2.1M (2,097,664 params, L=512, 3 seeds) Gated-Expander Ablation

| Arm | ms/step | StructB Conv45 | Prose Conv45 |
|---|---:|---:|---:|
| gated_w37_mixer_1x | 6.70 | 5.4585 | **3.6981** |
| gated_o13_3_mixer_1x | 5.43 | 5.4898 | **3.7063** |
| dense_swiglu_1x | **5.04** | **4.9900** | 3.7251 |

Both gated expanders beat dense SwiGLU on real Prose (3.6981 / 3.7063 vs 3.7251 BPB). Honest StructB reversal: dense_swiglu wins StructB (4.9900 vs 5.4585 / 5.4898) at this scale.

## Traps & Selector Audit

6/6 adversarial traps pass. Exact-Q multi-metric selector improves rank agreement from -0.8386 (Speed-Only) to +1.0000 (MinGate, matching oracle). Verdict: BREAKTHROUGH. GPU teardown: 0 B.
