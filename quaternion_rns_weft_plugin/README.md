# Quaternion-RNS Weft Plug-In Layer (Triton)

Related to #103, #123.

End-to-end fused Triton `78.1`-bit Quaternion-RNS ($\mathcal{H}(\mathbb{Z})/(p) \cong M_2(\mathbb{F}_p)$) plug-in layer for PyTorch:

- **Encode:** single-pass FP64 -> exact power-of-2 block-exponent `int64` quantization -> centered `fp16` residues across odd primes ($p \equiv 1, 3 \pmod 4$).
- **Compute:** K-chunked FP16 Tensor Core mod-$p$ batched GEMM ($8\,\mathrm{MKN}$ per prime via the $2\times2$ matrix representation) with exact FP32 accumulation bounded below $2^{24}$.
- **Decode:** in-register $\varphi_p^{-1}$ + Centered-Garner CRT reconstruction + exact power-of-2 unscale to FP64.
- **Autograd & Layers:** exact Hamilton conjugate-transpose backward ($\nabla_X = G \otimes W^*$, $\nabla_W = X^* \otimes G$) inside `torch.autograd.Function`, plus a Quaternion-Hermitian Symplectic block ($F^* = F$, $G^* = G$) conserving the real symplectic 2-form $\Omega$.

Two prime chains are benchmarked: `L8` (`62.24`-bit, 8 primes) and `L10` (`78.10`-bit, 10 primes).

## Hardware & Hygiene

All GPU timings were measured on an **NVIDIA GeForce RTX 3080 Laptop GPU** (`sm_86`), marked **`UNCONTROLLED_LAPTOP_NOT_CLAIMED`** (uncontrolled laptop thermals/clocks; not a controlled server benchmark). Timings are full end-to-end (`t_enc + t_gemm + t_dec`) on identical exact `float64` inputs. `WEIGHTS=0` (no weights written to disk; `gpu_mem_after_bytes = 0`).

## Full End-to-End Results (`512^3`)

| Regime | `cuBLAS FP64` | `Triton Quat-RNS L8` | `Triton Quat-RNS L10` |
| :--- | :---: | :---: | :---: |
| $\kappa = 10^{12}$ | `16.85 ms`, error `0.0` | **`2.28 ms` (`7.40x`)**, error `0.0` | **`3.10 ms` (`5.44x`)**, error `0.0` |
| $\kappa = 10^{15}$ | `16.85 ms`, error **`19.6%` (fails)** | `2.28 ms`, error **`156%` (wraps)** | **`3.14 ms` (`5.37x`)**, error **`0.0`** |

- Exact Hamilton backward and quaternion attention at $\kappa = 10^{12}$: `dX/dW err = 0.0` and `QuatAttn 0.0` vs `FP32` at ~`99%`–`100%` error.
- **Honest operating boundary:** `BF16`/`FP32` win for well-conditioned $\kappa \le 10^4$. Even at `512^3`, encode + decode (`~79%` of `L10` runtime) dominates the Tensor Core GEMM.

## 64-Layer Deep Symplectic Rollout (`256^2`, `depth = 64`)

- `BF16` wipes out the slow invariant (`100%` error); `FP32` drifts from `8.5%` (depth 8) to `29%` (depth 64).
- `L8` (`4.55x` vs FP64) and `L10` (`3.22x` vs FP64) hold `slowInv = 0.0` with symplectic $\Omega$ drift of `1.7e-13` (`L10`).

## Condition-Aware Hybrid Router (`64L, 256^3`)

Dispatching a heterogeneous 64-layer workload as 32 `BF16` / 16 `FP32` / 12 `L8` / 4 `L10` (zero `FP64`):

- **Adaptive Hybrid Router:** `27.3 ms`, `maxErr = 0.0`
- **Static FP64:** `155 ms` (**`5.68x` slower**), `19.6%` error
- **Always-On `L10`:** `52 ms` (**`1.91x` slower**), `0.0` error

## Files & CPU Verification

- `triton_quat_rns_weft_layer.py` — fused Triton kernels, `torch.autograd.Function` layer, symplectic block, and benchmark suite.
- `benchmark_results.json` — raw GPU telemetry and exported exact audit vectors.
- `verify_quaternion_rns_plugin_cpu.py` — zero-dependency, pure-stdlib exact `int`/`Fraction` verifier (`PASS=6/6, TRAPS=5/5`).
- `REPORT.md` — full benchmark tables and mathematical notes.

Run the CPU verifier (no GPU required):

```bash
python3 -I -B verify_quaternion_rns_plugin_cpu.py --audit-rns
python3 -I -O -B verify_quaternion_rns_plugin_cpu.py --audit-rns
python3 -I -B -W error verify_quaternion_rns_plugin_cpu.py --audit-rns
```

All three modes produce byte-identical stdout (`SHA-256: 793ef2b2199d100e8738b3a3339d618b64f4430e8823cd0918827283bcd0ea24`).
