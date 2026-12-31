# Four-bin LOP3 quadrature and fixed-order sparse ReLU²

This package counts pulses in four phase bins on CUDA SM 8.6 and checks the results against a Python integer reference. It also implements a sparse ReLU² down projection that keeps the original feature order through compaction and accumulation.

## Kernel contracts

A window has up to 32 ticks. Five unsigned 32-bit planes hold pulses, two phase bits, observations and expected ticks. The phase order is `00, 01, 11, 10`. Only pulses on observed and expected ticks count. The output includes the four counts, their sum, `I = n0 - n2`, `Q = n1 - n3`, and `I² + Q²`.

The missing flag marks an expected tick with no observation. The unexpected flag marks a pulse without an observation or anything observed outside the window. Preserve timestamps and loss counts with the summary. To compute power for a longer interval, add the bins first. The byte lookup covers eight observed ticks, starts at phase zero and reads the low bit first.

The sparse path counts active entries per warp, scans those counts and scatters entries in ascending feature order. Use the same 1D grid for count and scatter, with a block size divisible by 32 and enough blocks to cover `K`. Allocate one count and offset per launched warp, `K` indices and `K × stride` values, with `stride ≥ M`. For `K = 0`, run the prefix with zero warps and skip count and scatter.

Each output accumulates finite terms using FP32 fused multiply-add in that feature order, then rounds once to BF16. W8 stores signed bytes. W4 packs two columns per byte with zero point 8 and requires even `N`. Both use FP16 scales in groups of 128 features. A different summation order can change BF16 outputs. [Companion sparse kernels](https://github.com/Moissanite-Labs/kernels/pull/43)

## RTX 3080 Laptop GPU results

The GPU matched the oracle on 3,126 original plane fixtures, 7,776 adversarial plane fixtures and all 256 bytes. The unpack baseline and both observer arms also matched. The ragged W4 and W8 smoke check matched 160 BF16 outputs over 20 runs and verified the compacted indices each time.

Each arm used 20 warmups and 100 synchronized CUDA event samples. The quadrature arms read the same resident inputs and write the same ten output fields. The baseline unpacks in registers and uses signed INT8 dot products with INT32 accumulation. The shadow arms write the same count and validity records. The enabled arm also reduces four separate sums per block.

| Windows | LOP3 / unpack p50 throughput | >1.2× | Shadow p50 overhead | Shadow p95 overhead | <1% p95 |
| ---: | ---: | :--- | ---: | ---: | :--- |
| 1,024 | 1.000000× | Fail | 0.0000% | 0.0000% | Pass |
| 65,536 | 1.032258× | Fail | 20.0000% | 0.0000% | Pass |
| 1,048,576 | 1.017391× | Fail | 0.9346% | 0.9259% | Pass |

The shadow gate compares the two arms' p95 latencies. The p95 of overheads computed within pairs was 25.0000%, 20.0000% and 1.8692%, in size order. The shortest timings landed on the same CUDA event values. The synthetic observer skips source acquisition, staging and logging transfers.

| Layout | Changed winners vs first launch, fixed / atomic | Wrong winners vs oracle, fixed / atomic | Fixed p50 / p95 | Atomic p50 / p95 |
| :--- | :--- | :--- | :--- | :--- |
| W8 | 0/100 and 99/100 | 0/100 and 100/100 | 166.912 / 177.152 µs | 14.288 / 14.336 µs |
| W4 | 0/100 and 99/100 | 0/100 and 100/100 | 144.384 / 145.120 µs | 12.288 / 13.312 µs |

A launch counts if any of its 128 zero-margin pairs changes winner. Fixed order passed the zero-flip gate for both layouts. The atomic arm reserves compact slots with warp `atomicAdd` and uses the companion warp-partial reduction. With the same serial reduction and only atomic compaction, 99/100 W8 launches and 99/100 W4 launches changed winners relative to their first launch.

The run sampled 13.230–18.215 W, 54–56 °C and a peak of 261,029,888 B of allocated device memory. NVML power is averaged over one second on this GPU, so a reading can span several arms. After exit, PyTorch reported 0 B allocated and reserved. NVML showed 1,114,112 B in use, and `nvidia-smi` showed 2 MiB and zero compute processes.

The FP16 speed gate, acquisition-to-export latency, event-loss accounting, alarm and rollback parity, and detection gain at a 1% false positive rate still need an integration run. Raw timings and NVML samples are in [rtx3080_bench_results.json](rtx3080_bench_results.json).

## Reproduction

Run the CPU verifier in the package directory. Each mode ran 134,608 checks with the same output.

```bash
export CUDA_VISIBLE_DEVICES=""
python3 -I -B verify_cpu_ref.py
python3 -I -O -B verify_cpu_ref.py
python3 -I -B -W error verify_cpu_ref.py
sha256sum -c --strict SHA256SUMS
```

For GPU reproduction, set `GPU_PYTHON` to the GPU environment's Python interpreter and `HOST_RESOURCE_GUARD` to the local `host_resource_guard.py`. Use the CUDA toolkit, the NVIDIA driver and its NVML library. The runner exports the fixture and compiles for SM 8.6 with `--ftz=false` in a temporary directory. If PyTorch is installed, the runner also reads its allocator counters after teardown.

```bash
CUDA_VISIBLE_DEVICES=0 "$GPU_PYTHON" -I -B "$HOST_RESOURCE_GUARD" \
  --exec --min-mem-gib 12 --require-gpu-idle --max-gpu-mib 50 \
  "$GPU_PYTHON" -I -B bench_rtx3080.py --output rtx3080_recheck.json
```
