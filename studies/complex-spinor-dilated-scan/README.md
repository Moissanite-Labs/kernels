# Complex spinor dilated scan

A Triton kernel and a preregistered GPU study for a dilated complex recurrence, `z[t] = w[t] z[t-d] + v[t]`. The kernel scans the recurrence in one warp per lane with a matching reverse pass, and the study tests it against causal self-attention on byte-level language modeling. This directory holds the kernel, the sealed experiment record, and an offline CPU verifier that re-checks every archived number.

## Headline results

- All four numerical and compiler gates pass. Worst relative error is 3.53e-7 forward and 4.36e-7 for the vector-Jacobian product, with ring parity 3.34e-6 absolute, across 297 compiled variants with zero register spills and zero shared-memory bytes.

- The complex spinor arm won all 15 WikiText-2 test NLL comparisons against Flash SDPA attention, by 0.1020 to 0.2526 nats/byte across lengths T = 64 to 1024.

- At T = 1024 greedy decode, the complex arm beat attention on latency (1.547 vs 1.662 ms/byte) and energy (17.36 vs 16.92 tokens per joule), with a 22,016-byte cache against 2,160,640 bytes, which is 98.1x smaller.

- At T = 1024 training, the hybrid arm led attention on both aggregates (6.58 vs 7.81 ms/step, 9,081 vs 7,594 tokens per joule).

- On a mod-32 oscillator task trained at length 64 and tested at length 512 (8x extrapolation), the real and complex recurrent arms completed 765/768 and 764/768 greedy sequences exactly. Flash SDPA with RoPE completed 0/768.

- The preregistered dominance claim failed. Attention trained faster at T <= 512, no arm won all-length speed or energy dominance, and the uniquely-complex oscillator gate failed.

## Verify on CPU

```bash
python3 -I -B verify_audit.py
python3 -I -B mutations.py
```

The audit prints a JSON status with `"status": "PASS"` and exits 0. The mutation suite reports all negative controls killed with zero survivors. Both programs run under `-I -B`, `-I -O -B`, and `-I -B -W error` with byte-identical output. numpy is the only dependency; no GPU, no training code, no network, and no host paths are required.

The verifier is fully self-contained: it reads only files in this directory. It regenerates the numerical reference from seeded inputs using independent 2x2 real matrix and FIFO ring-buffer implementations, recomputes every paired margin and unrounded decision from the CSV tables, and checks SHA256SUMS coverage.

## Layout

- `triton_complex_dilated_scan.py`: the kernel, using TwoSum and explicit fused multiply-add compensation in FP32

- `experiment.py`, `numerical.py`: training and dense-oracle code used on the GPU (requires CUDA; not needed for verification)

- `verify_audit.py`, `mutations.py`: portable offline audit and negative-control suite

- `PREREGISTRATION.json`: sealed design parameters, seeds, architectures, and kill gates

- `NUM.json`, `CPU_REPLAY.json`, `VERDICTS.json`: archived numerical records and decisions

- `E_WIKI.csv`, `E_OSC.csv`, `DECODE.csv`: per-run result tables

- `scan_arrays.npz`: raw numerical tensors

- `REPORT.md`: the full study report

- `SHA256SUMS`: checksums for every staged file

## Limits

Attention was faster for training at T <= 512 and for decode at T = 512, and the complex arm's T = 1024 decode win reverses on one of three seeds. Board power sampling is coarse relative to the board's refresh interval, so small energy differences are uncertain. `REPORT.md` carries the full evidence, including every failed gate.
