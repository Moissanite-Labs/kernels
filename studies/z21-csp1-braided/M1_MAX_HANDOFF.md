# M1 Max handoff for orda-aska

**Primary question.** On the 64 GiB M1 Max, does the packed Z21 projection including the signed Hadamard transform beat both dense libraries and direct packed Zorn multiplication for queued single-row inference? Only CPU replay has run here. The Metal source, compiler, driver, performance and energy remain unverified.

## Run and return

Use the sealed directory including the scheme witness. Use a native arm64 macOS Python environment with NumPy, PyTorch with MPS and MLX supporting [custom Metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) and [asynchronous evaluation](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.async_eval.html).

Keep the machine plugged in. Record OS, power mode, temperatures, foreground load and GPU core count. The harness disables MPS CPU fallback and checks the chip, memory size and MLX device name.

```sh
set -eu
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c PREREG_SHA256SUMS
shasum -a 256 -c SHA256SUMS
python3 run_metal_bench.py --smoke
# Future peer hardware run only
python3 run_metal_bench.py --device metal > m1max_results.jsonl
```

Return the original JSONL, stderr, exit status and machine notes. Require a final `{"complete": true}` record. Keep the first failure and all slow trials. A failed check or missing backend invalidates the comparison. The smoke test runs generated scalar formulas against dense CPU products and emulates packing, lane reduction and rotation indexing. It does not compile MSL.

## Frozen workload

- Set `K=N=4096`. Use a fresh PyTorch CPU generator seeded with 28 for each case. Draw one normal FP16 activation matrix by rounding FP32, then sequential independent weight tensors scaled by `sqrt(2/K)` before half rounding. Upload once, prebuild dense matrices, compile and check before timing. No calibration or Deconv refit in this test.

- **Primary** uses `M=1` and 64 independent projections with distinct weights on the same activation, queued with a single synchronization per arm. A full sweep reads a logical 2 GiB of dense weights, 256 MiB of tied FP16 weights or 68 MiB of codes and scales. These are operand sizes; physical DRAM bytes need counters.

- **Secondary** uses a single projection synchronized after each dispatch sequence at `M=1,16,256,1024`. Each case reuses weights. Separate dispatch latency, cache effects and steady-state throughput. All M values use the same row kernel to reveal its prefill crossover.

- Run five warm-up rounds and 21 paired rounds in cyclic arm order. Time with a host monotonic clock through [MLX synchronization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.synchronize.html) or `torch.mps.synchronize()`. Include dispatch and output allocation, exclude CPU setup and transfers. Keep all wall times in microseconds per projection.

## Math and validation

Weights act on the left in `[a,b,u1,v1,u2,v2,u3,v3]` order. One 32-thread SIMD group handles one row and one output octet. Each lane visits input blocks `lane + 32t`. Compare Z21's 21 products and 20+19+32 CSE adds with direct Zorn's 32 products and 24 adds before accumulation. Use FP32 registers, eight SIMD reductions and FP16 stores.

For `I=K/8, J=N/8`, pack low-even unsigned nibbles in `q[J,I,4]`, FP16 gains in `[J,I/64,8]` and a 16-entry FP16 table. Shuffle the indexed level, multiply by the gain in FP32, round once to FP16, promote and evaluate.

Time a separate signed `H64/8` front end across input blocks per component. Apply the same sign to all eight components. Each lane handles partners 32 apart, exchanging with XOR partners over five stages and combining locally at the sixth.

Every arm must produce finite FP16 outputs with relative L2 error at most 0.003 versus CPU FP32 expanded Zorn using the matching operands. Check rotation against its own reference. Log the decoded projection's relative error versus unquantized output separately.

For each round divide the fastest control's time by the candidate's time. Require **median ratio >1.10 and at least 16/21 ratios >1**. Only the queued `z21_q` comparison is primary. All other flags are exploratory.

| Candidate | Controls used each round |
|---|---|
| `z21_q` including rotation | `zorn_q` including rotation, `mlx_q_core`, `mps_q_core` |
| `z21` FP16 | `zorn`, `mlx`, `mps` |

Dense quantized controls use expanded decoded half weights and pre-rotated inputs, giving dense a conservative advantage. `rotate` and `z21_q_core` isolate costs. `timing_only_lut4_vs_raw_dense` compares different numerical functions. If direct Zorn wins, preserve tying and drop the rank-21 schedule for that regime.

## Separate diagnostic pass

Record GFX + GFX1 DCS reads, GPU clocks, utilization, compositor spikes, memory pressure and whole-system joules over fixed repeated windows. Cache reuse and governor behavior can distort a nominal 400 GB/s roof. Keep profiling separate from primary times.

For a CPU control, compare Accelerate SGEMM at natural leading dimension and +128 bytes per row. Report CPU AMX/NEON separately from Metal. Do not infer CPU hardware usage from a GPU benchmark.

After projection parity, test ordered quaternion scan forward and reverse against the CPU stack, then growth and held-out loss. These require a separate preregistration before model or tokens/J claims.
