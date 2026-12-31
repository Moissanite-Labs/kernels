# Kalman CSp(1) Zorn 8D LUT4 CUDA-Graph Decode with Learned Symbolic Routing

A live NVIDIA GeForce RTX 3080 Laptop GPU study (8 GiB, SM_86, 4 MiB L2) of cached decode for a quaternion Kalman-filter language model on the CSp(1) affine group. Three arms run on one board: a dense RoPE transformer, a dense FP32 Kalman observer, and a packed arm that combines Zorn 8D structure with LUT4 4-bit weight codes inside CUDA graphs.

A learned low-rank trigger routes held-out symbolic graph queries to a typed executor, and a Riccati verifier checks each executed answer. The preregistered protocol, the sealed live receipt and the CPU audit script are all included.

The preregistered overall verdict is KILL: 5 of 6 gates pass. Gate 1 fails on one cell, the toy width d=256 at L=2048, which measured 1.9117x tok/s against a preregistered 2.00x floor over RoPE. Every other L=2048 cell clears the floor.

The packed arm beats RoPE on pooled tok/s and on tok/J at all 14 cells. The full table and the disclosure are in [REPORT.md](REPORT.md).

## Live verdict on the RTX 3080 Laptop GPU

One prospective device run on 29 December 2026. Python 3.12.16, PyTorch 2.15.0+cu132, Triton 3.9.0. All numbers come from the sealed receipt at `gpu/STAGE1_VERDICT.json` (file SHA-256 `4fed7877816421325eab70db697989ad2b8d38c420081e9ab86f0fb4a98ae964`).

| Gate | Registered scope | Result | Decisive measurement |
| --- | --- | --- | --- |
| Gate 1 | Pooled tok/s over RoPE at every L=2048 cell, plus dense-Kalman ratios at d>=2048 | KILL | d=256, L=2048 measured 1.9117x against the 2.00x floor; all other L=2048 cells pass at 4.18x to 8.28x |
| Gate 2 | Signed 2T word preservation and byte-drift limits | PASS | 3,456/3,456 exact, 0.0000 positive bpb drift, max mixed penalty +0.009272 bpb |
| Gate 3 | Same cells in gross NVML tok/J | PASS | 2.81x to 8.30x joint over RoPE at L=2048; 1.74x to 5.87x incremental over dense Kalman |
| Gate 4 | Held-out symbolic graph routing accuracy and negative rates | PASS | 280/280 exact, +31.43 pp minimum gain over innovation routing, 0/280 swaps, 1/560 false triggers |
| Gate 5 | Monotone width scaling and a positive bandwidth fit | PASS | Incremental tok/s 1.495x, 2.594x, 4.143x, 5.858x across widths; fit R² = 0.999912 |
| Gate 6 | Wall time, memory limits, cleanup and mutation audit | PASS | 201.6 s of 280 s, exit allocated 0 B, 18/18 mutations rejected |

## Contents

| Path | What it is |
| --- | --- |
| `PREREG_DOOR45.md`, `GRAPH_PROTOCOL.md` | Preregistered protocol and graph-routing protocol, sealed before the run |
| `PREREG_SHA256SUMS` | Sealed manifest; `sha256sum -c` verifies all 50 sealed files |
| `gpu/STAGE1_VERDICT.json` | Sealed live receipt with the full NVML power trace |
| `audit45.py` | CPU replay of the verdict plus 18 registered corruption tests |
| `run_door45_gpu_bench.py` | The live runner that produced the receipt |
| `data/`, `quality_assets/`, `graph_assets/` | Frozen datasets and FP32 observer checkpoints the seal covers |
| `REPORT.md` | Full results, the 14-cell table and the M1 Max handoff |

## Replay the audit on CPU

```bash
cd studies/kalman-zorn-l2-crossover-symbolic-routing
export CUDA_VISIBLE_DEVICES=""
python3 -I -B audit45.py gpu/STAGE1_VERDICT.json
sha256sum -c PREREG_SHA256SUMS
```

The audit exits 0 with `replay: true` and 18/18 mutations rejected. No CUDA device is touched.

Receipt SHA-256: `c0635447126920bae5a8b945198499ee7d9fb88167b59dbf0b93d2f8e3254ba6`.
Preregistration SHA-256: `0370ced646361102aac243884b6dfc7b252315f372b8093bd53012058a7b1cea`.

## Apple Silicon handoff

[REPORT.md](REPORT.md) closes with an M1 Max SLC-crossover handoff for orda-aska. The RTX 3080 has a 4 MiB L2 while the M1 Max has a 48 MiB SLC over unified memory, which moves the predicted cache-resident crossover width.
