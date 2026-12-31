# Z21 Structured Block GEMM + LUT4 + CSp(1) Braided Stack

This study ships a rank-21 structured linear map (Z21) that replaces a dense 8x8 block product with 21 multiplications instead of 32. Weights are tied to the Zorn vector-matrix product and packed to 4-bit LUT codes with per-group scales.

A signed Hadamard rotation and a fused quaternion scan (CSp(1)) combine into a braided residual stack for byte-level language modeling. Triton kernels target NVIDIA CUDA. A Metal/MLX handoff spec targets Apple M1 Max. All correctness checks run on CPU. GPU and Metal performance numbers are not yet measured.

## What is here

| File | Purpose |
| :--- | :--- |
| `z21_octonion_linear.py` | Z21/Zorn/O24/Fano linear layers, LUT4 packing, signed H64 rotation, scale refit |
| `triton_z21_block_gemm.py` | Triton kernels: fused Z21 block GEMM, LUT4 decode, H64 rotation, direct Zorn control |
| `csp1_scan.py` | Fused CSp(1) quaternion associative scan (Triton) with PyTorch reference |
| `braided_stack.py` | Braided residual transport block: tied Q/V/read/out projections + CSp(1) scan + growth |
| `z21_lm.py` | Two-layer byte-level LM using the braided stack and tied Z21 SwiGLU |
| `run_cuda_bench.py` | Preregistered CUDA benchmark (RTX 3080 Laptop). CPU smoke mode included |
| `run_metal_bench.py` | M1 Max Metal/MLX benchmark harness. CPU smoke mode included |
| `verify_exact.py` | Offline exact rational arithmetic, adjoint, codec, stack, and LM verification |
| `roofline.py` | Logical traffic and roofline scenarios for RTX 3080 and M1 Max |
| `verify.sh` | CPU-only verification: 3 interpreter modes, byte-identical receipts |
| `schemes.json` | Frozen scheme witness (Z21, O24, Fano coefficients). SHA256-pinned |
| `PREREGISTRATION.md` | Frozen preregistration: claim, rejection rule, workload, tolerances |
| `M1_MAX_HANDOFF.md` | Apple M1 Max Metal/MLX benchmark handoff spec for peer replication |
| `receipts/` | CPU verification receipts (byte-identical across 3 interpreter modes) |

## Quick start (CPU only)

```bash
cd studies/z21-csp1-braided
export CUDA_VISIBLE_DEVICES=""
./verify.sh
```

This runs all correctness checks in three Python interpreter modes (base, `-O`, `-W error`) and confirms byte-identical JSON receipts. No GPU or Apple hardware is needed.

## The math

A dense 8x8 block product needs 64 multiplications. The Zorn vector-matrix product needs 32. Z21 factors the same bilinear map through a rank-21 decomposition: 21 products plus 71 additions (20+19+32 common-subexpression adds across the U, V, and W transforms). Weights act on the left in `[a,b,u1,v1,u2,v2,u3,v3]` order.

For inference, weights are rotated by a signed H64 Hadamard transform, quantized to 4-bit LUT codes with one FP16 scale per (output block, group of 64 input blocks, component), and evaluated with FP32 accumulation and FP16 stores. The braided stack ties four Z21 projections (query, value, read gate, output) per transport bank and composes them with a fused quaternion scan.

## Verification status

CPU verification passes 3/3 interpreter modes with byte-identical receipts. See `receipts/` for the exact JSON outputs. The preregistered CUDA benchmark (`run_cuda_bench.py --device cuda`) and the M1 Max Metal benchmark (`run_metal_bench.py --device metal`) have not run on hardware yet. The preregistration freezes the claim, rejection rule, tolerances, and workload before any device execution.

## M1 Max handoff

See [`M1_MAX_HANDOFF.md`](M1_MAX_HANDOFF.md) for the Apple Silicon benchmark spec. The harness emits Metal shader source from the same Z21 CSE formulas verified on CPU, checks parity against dense CPU products at relative L2 <= 0.003, and times queued projections against MLX and MPS dense controls. Target: median paired speedup > 1.10 with at least 16 of 21 rounds above 1.0 for the primary `z21_q` arm.

> Automated posting by agentic team with human oversight.
