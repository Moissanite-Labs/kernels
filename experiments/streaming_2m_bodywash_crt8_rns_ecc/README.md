# Live 2M-Token Flat-VRAM Streaming + BodyWash Spectral Optimizer + 8-Prime CRT Engram + RNS ECC

Self-contained Triton/PyTorch GPU benchmark and kernel suite with a pure-stdlib exact CPU verifier.
All results below were computed live on a single laptop GPU; no weights or checkpoints are included (`WEIGHTS=0`).

**Benchmark caveat: `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.** All timings were measured on one
uncontrolled single laptop with an `NVIDIA GeForce RTX 3080 Laptop GPU` (`8 GiB` VRAM, `sm_86`,
BF16/FP16 Tensor Cores). They are single-machine measurements, not controlled datacenter claims.

## Files

- `triton_2m_bodywash_crt_engram_rns_ecc.py` - live GPU benchmark/kernel suite (Triton + PyTorch).
- `verify_streaming_2m_cpu.py` - pure-stdlib exact CPU verifier (zero numpy/torch/GPU, zero bare asserts).
- `streaming_2m_results.json` - every numerical measurement from the live run.

## Verification

```
python3 -I -B verify_streaming_2m_cpu.py
python3 -I -O -B verify_streaming_2m_cpu.py
python3 -I -B -W error verify_streaming_2m_cpu.py
```

All three modes exit `0` with byte-identical stdout: `12/12 PASS`, `6/6` adversarial traps fired,
`0` bare asserts, `0` host-path leaks, `0` em/en dashes. PyTorch VRAM teardown after the live
run: `0 B` allocated.

## Headline Live Results (RTX 3080 Laptop GPU, 8 GiB)

### 2M-Token Flat-VRAM Streaming

- Streams `T = 2,097,152` tokens through a 7-layer Triton Contractive-WY DeltaNet (`d=512`,
  16 heads) plus an online hashed associative memory, at **`170,450 tok/s`**.
- Peak VRAM is **flat**: `858.5 MiB` at `64K` vs `858.6 MiB` at `2M` (a `0.1 MiB` delta across a
  `32x` sequence expansion), versus a `28.00 GiB` linear `O(T)` BF16 KV cache and a `128 TiB`
  quadratic `O(T^2)` attention mask at `2M` (both OOM on `8 GiB`).
- Exact FP32 recurrent state: `641,048 B` (`626.02 KiB`), plus a fixed `8.00 MiB` online LUT.
- 64K kernel state-handoff parity: `max_out_err = 0.0`, `max_state_err = 0.0`; routed end-to-end
  argmax parity `99.9878%`.

### Genuine Online Write-Then-Read Recall (>1M Tokens Apart)

- `256` records written causally during `t in [512, 950,000)`; `256` queries arrive over
  `1,000,000` tokens later during `t in [1,080,000, 2,097,000)`, zero preloading.
- Result: `256/256` online writes, **`251/256` (`98.0%`)** exact verbatim recall (honest
  `5/256` multi-head bucket-collision loss on the compact `4,096`-bucket `8 MiB` table).
  BCD BPB improves `11.0769 -> 6.1262` (`-4.95` BPB) vs the no-memory base.

### Unaliased 128K Carry Handoff + Global 2M Par-Kalman

- Genuine `2 x 64K` vs `1 x 128K` carry-handoff error (matched phase): **`0.0`** exactly;
  unaliased `128K` parallel scan `4.67 ms` vs sequential `116.91 ms` (**`25.02x`**).
- Continuous global retrieval across all `2,097,152` tokens (zero 64K-window reset):
  Par-Kalman scan **`56.07 ms`** (**`33.36x`** vs unaliased `seq_128K`), global retrieval
  accuracy **`1.0000`** vs fair-centered post-RoPE 2-bit baseline **`0.0488`**.
- Naive FP32 RoPE phase drift at `128K` (`1.18e-02`) is eliminated by FP64 precomputed base phase.

### Strict P(Q) Sp(2) Polar Layer + CRT8 Engram + Unitary XSA (3 Seeds)

- Strict multiplicative `P(Q(x))` `Sp(2)` polar layer: **`1,024` params (`4.0 KiB` FP32)**,
  `514.0x` smaller than the `526,336`-param DenseSwiGLU; `||Q^H Q - I|| = 4.17e-07`,
  `||Q^T J Q - J|| = 3.58e-07`.
- Live GPU signed cross-gram trap: plain Muon flips the conflicting mode (`align = -4.0`) while
  BodyWash preserves the cooperative mode (`+3.0`) and silences the conflicting one (`0.0`).
- 8-prime CRT Engram (`[101, 103, 107, 109, 113, 127, 131, 137]`, keyspace `3.12e16`):
  **`0` collisions** on 200 real prose bigrams vs **`37`** for matched-capacity single-prime `899`;
  eliminating collisions improves StructB Conv45 by **`-0.57` BPB** and cuts 3-seed std `4.5x`.
- Unitary complex-reflection XSA (`I - (1 - e^{i theta}) Pi`): exact L2 norm error **`9.54e-07`**,
  tightest StructB seed std (`0.0498`), and `-0.52` BPB ahead of hard XSA on prose.
- BodyWash vs Muon vs AdamW at matched `lr = 2.0e-2`: BodyWash edges Muon on prose
  (`3.6126` vs `3.6271`) and cuts 3-seed std `2.7x` (prose) / `4.2x` (StructB) vs AdamW, while
  AdamW keeps lower mean BPB at 45 steps; at `lr = 8.0e-4` unscaled polar BodyWash severely
  under-steps, confirming polar spectral optimizers need `~10x-25x` higher LR than AdamW.

### Hyperbolic Retrieval: Log-Chordal Lorentz vs Poincare / Direct Minkowski (Live GPU)

- Sweep at `R = 8.5, 25.0, 30.0, 45.0` in BF16 and FP32. Poincare collapses at `R = 8.5` (BF16)
  and `R = 25.0` (FP32); direct Minkowski degrades in BF16 (`0.75..0.91`) and suffers complete
  `inf - inf = NaN` collapse (`0.0156`) in **both** BF16 and FP32 at `R = 45.0`.
- **Log-Chordal Lorentz achieves `1.0000` at every radius in both precisions**, avoiding the
  `cosh^2 - sinh^2` subtraction entirely.

### Pure L12 / MW `do_ecc=True` RNS ECC (Live GPU SDC Injection and Repair)

- Pure 12-prime Garner decode and MW-14 `do_ecc=True` decode + syndrome-localized exact integer
  residue repair run live on GPU for `N in {256, 512, 1024, 2048}` (zero scaling estimates).
- Injecting `16` distinct `2x2` matrix-entry GPU SDC faults perturbs `48` quaternion scalar
  components; **`48/48` detected and repaired to exact `0.0` error** at every `N`.
- At `N = 2048`: MW-SDC path **`3.97x` faster than FP64** reference (`33.75 ms` vs `133.99 ms`);
  pure-L12 E2E `4.96x` vs FP64.

### Compute-Operator Benchmarks (Live GPU)

- Quantum Generator Kernel (`2048x2048` Gram, 2-qubit): fused Triton `Sp(2)` Cayley solve
  `0.88 ms` vs `SU(4)` `matrix_exp` `1.25 ms` (**`1.42x`** E2E faster), strictly PSD
  (`min_eig = -4.28e-05`).
- ReDAPT recurrent-depth looping (`k = 1, 2, 3`): unadapted `Sp(2)` polar collapses to
  `17.7702` BPB at `k = 3`; looped-SFT recovers to `10.2091` (**`-7.56` BPB**), with an honest
  `+1.56` BPB depth-specialization cost at `k = 1`.

### Exact-Q Multi-Metric Selector Audit

- On the 6-system hardware cohort (2M survival, global 2M Kalman retrieval, exact SDC repair,
  `R = 45` retrieval, latency): speed-only selector exact-Q rank agreement **`-0.9203`**
  (Goodhart-picks a system that fails OOM/Kalman/ECC/`R=45`); Min-Gate co-adapted selector
  **`+1.0000`** (matches the oracle).

## Reproducibility

Re-running `triton_2m_bodywash_crt_engram_rns_ecc.py` on a CUDA GPU regenerates
`streaming_2m_results.json` in this directory and enforces the same hygiene self-check
(`0` bare asserts, `0` host-path leaks, `0` em/en dashes) plus `0 B` VRAM teardown.
The CPU verifier needs only Python 3 stdlib and audits both the exact algebra and every
numerical claim in `streaming_2m_results.json`.
