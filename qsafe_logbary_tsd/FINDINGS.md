# Findings: `DetReduce-TSD` & `Q_safe` `int64` Log-Barycenter `k_bias` Merge

## Claims, Verbatim Formulas & Falsifiers

1. **`DetReduce-TSD` Zero-ULP Segmented/Tree Reduction (`qsafe_logbary_tsd/detreduce_tsd.py:L209-L511`, `triton_kernels.py:L153-L286`):**
   - **Formula:** Selecting per-segment $M = \operatorname{ceil\_pow2}(\max_i |x_i|)$ and $Q_{\text{safe}} = \operatorname{clamp}(62 - \lceil \log_2 N \rceil - e_{\max}(M), -60, 52)$ guarantees $N \cdot |x_i| \cdot 2^{Q_{\text{safe}}} \le 2^{62}$ and $\sum_i |\operatorname{round}(x_i \cdot 2^{Q_{\text{safe}}})| < 2^{63} - 1$ for $N \le 2^{50}$, eliminating signed `int64` wraparound across any split tree or permutation.
   - **Result:** `0`-ULP invariance across `20` split/permutation/ragged-batch configs (`fp32` & `bf16`) and `r_t = pi_train / pi_inf == 1.0`, `0` clipped tokens in `[0.5, 2.0]` MOPD/GRPO IS regime, `ESS = 1.0000` (CPU stdlib, CPU PyTorch, and live RTX 3080 `sm_86` Triton).
   - **Falsifier / Negative Control:** Fixed `Q=30` overflows (`l1_ratio > 1.0`) on `4096 * 2.5e6`; naive sequential FP32 yields `15` distinct digests across `20` permutations and naive BF16 log-probs drift by `2-4` ULP on vocab reorder.
2. **`Q_safe` `int64` Log-Barycenter `merge` with `0-bpw` `k_bias` Log-Mass Gauge Shift (`qsafe_logbary_tsd/log_barycenter_kbias.py:L87-L315`, `triton_kernels.py:L289-L410`):**
   - **Formula:** For centered keys $\tilde{k}_j = k_j - b_k$ and $c = e^{s \cdot q_t^\top b_k} > 0$, pure softmax cancels $c$ identically (`42/43`), whereas hybrid exp+linear attention has exact discrepancy $o_{\text{true}} - o_{\text{shifted}}(\gamma) = \frac{(c-\gamma) Z_{\text{lin}} Z_{\tilde{\exp}} (o_{\tilde{\exp}} - o_{\text{lin}})}{(Z_{\text{lin}} + c Z_{\tilde{\exp}})(Z_{\text{lin}} + \gamma Z_{\tilde{\exp}})}$, vanishing iff $\gamma = c$ ($\log Z_{\exp} = \log Z_{\tilde{\exp}} + s \cdot q_t^\top b_k$).
   - **Result:** Applying `+s * (q^T b_k)` cures the exact `5376/8023` naive corruption to `0` in exact-$\mathbb{Q}$, `3.8e-9` (stdlib) / `1.11e-8` (CPU PyTorch & `sm_86` Triton) (`< 1e-6`), `0.0` vs uncentered raw keys on outlier `k_bias` (`naive = 0.618111`), `0`-ULP across `16` KV permutations and `6` 3-branch merge orders (`-116/3185`, `91/18`), and `0.0` BF16 constant-anchor error (curing `1/512` weight-sum defect / `3/1024` raw error; `16,384/16,384` Sterbenz pairs in `[1, 2)` exact).
3. **Explicit Linear-RoPE Obstruction Guard (`qsafe_logbary_tsd/log_barycenter_kbias.py:L36-L85`, `triton_kernels.py:L318-L350`):**
   - **Falsifier / Witness:** Pythagorean $SO(2)$ rotation $R = \frac{1}{5}\begin{psmallmatrix}3 & -4 \\ 4 & 3\end{psmallmatrix}$ yields $R^3(4,1)\cdot(1,2) = -394/125 < 0$, breaking `log Z_lin` and barycenter positivity. Both pure-Python and PyTorch/Triton paths fail closed with `RoPELinearBranchObstructionError` on `linear_branch_uses_rope=True` or any negative linear inner product/mass (`7/7` guard controls triggered; `0` bare `assert`s).
   - **Boundary (`bf16`):** Pre-subtraction rounding still zeroes $|\Delta| < 2^{e-8}$ and even-LSB half-ULP ties (`1/256` at `w=1` -> `0`) and overshoots odd-LSB ties `2x` (`129/128 + 1/256 -> 1/128`).

## Verification Receipts

- **Exact-$\mathbb{Z}/\mathbb{Q}$ Cross-Oracle (`verify_exact_oracle.py`):** `6/6` PASS, `3x` bit-exact (`-I -B`, `-I -O -B`, `-I -B -W error`), `payload_sha256: 5225227a0e41e41bc50bb408d64235ffe2a70dc071a5fc02fd34e8b1f08eab41`.
- **Stress Suite (`test_qsafe_logbary_tsd.py`):** `6/6` PASS, `3x` bit-exact, `payload_sha256: 80b8f022a95b7d3002215ed52b88bfaa84bd664372f48e638152b065b6a81344`.
- **PyTorch CPU + Live `sm_86` Triton (`test_torch_triton_parity.py --cuda`):** `269/269` `bf16` bit-exact, `0`-ULP `sm_86` row/logprob parity, `1.11e-8` witness error, `0` bytes VRAM allocated after teardown.
- **Scope Disclosure:** Live GPU parity was exercised on RTX 3080 (`sm_86`); Hopper (`sm_90`) and Blackwell (`sm_120`) portability follows from using standard Triton `tl.int64`/FP64 ops without SM90-only TMA/Gluon intrinsics, and has not been benchmarked on physical `sm_90`/`sm_120` silicon here.
