# RTX 3080 copy calibration

These two benchmarks test whether a queue model predicts copy timings on an RTX 3080 Laptop GPU (`sm_86`). The study includes the CUDA source and recorded samples. A Python replay refits the model and checks the verdicts on a CPU.

## Results

| Gate | Verdict | Median error on 186 held-out probes | Reversals beyond 3% |
| --- | --- | --- | --- |
| Step 0 PCIe, two streams | PASS | 4.57% | 0/372 |
| Step 0 PCIe, one stream | PASS | 1.83% | 0/0 |
| Step 0 `cp.async`, runtime waits | FAIL | 8.27% | 0/0 |
| Step 0B `cp.async`, literal waits | FAIL | 6.90% | 1/404 |

The two PCIe streams were 1.757× as fast as one across the held-out probes by median. A one-stream run forces serialization in software. The zero pair counts for that arm and the runtime copy arm mean the model tied the candidate orders at equal tile and buffer counts.

On matched 64-tile loops, a fixed `wait_group B-1` ran 3.602× as fast as `wait_group 0`. Selecting the same wait depth through `switch(k)` took 2.165× as many cycles as the fixed instruction. A separate shared-memory test used a software XOR mapping that sent 32 lanes to one bank. Its dependent loads took 3.689× as many cycles as the odd-pitch control.

In Step 0B, the static schedule won all 294 comparisons against both baselines over 16 to 64 tiles and two to seven buffers. Median speedups were 3.123× over waiting after every tile and 1.452× over draining after each batch. At 64 tiles the static lag sweep reached a plateau at depth six. Depths six through nine took 4,506, 4,505, 4,490 and 4,468 cycles.

The static fit still missed the 5.0% error limit and reversed an order. At 80 tiles and six buffers it predicted that batch six would beat lag three. Batch six took 9,204 cycles and lag three took 8,924.

The [isolation sweep](step0b/isolation/contrast.csv) reproduced the loss at 3.23%. At a fixed 512-byte sink, widening the copy from 512 bytes to 2 KiB changed batch six from 31.30% faster to 1.92% slower. The full sink and partial last batch pushed the loss past 3%.

These speedups show what one warp can gain from a fixed schedule on this device. The two async-copy failures keep automated planner deployment gated. The measured plateau and reversal are cases a planner would have to predict before choosing schedules automatically.

## Replay on a CPU

Run from this directory with Python 3.10 or newer. The verifier uses the standard library and reads the records in place.

```sh
sha256sum -c SHA256SUMS
python3 -I -B verify_replay.py
./r4.sh
```

The replay reports `STEP0_PCIE=PASS`, `STEP0_CP_ASYNC=FAIL` and `STEP0B_CP_ASYNC_STATIC=FAIL`. It exits zero when it reproduces those verdicts and the saved results. The shell script compares stdout byte for byte in normal, optimised and warnings-as-errors Python. `make verify-cpp` also checks all 1,554 fitted issue schedules with a C++20 verifier.

## Measurement and scoring

The device had 48 streaming multiprocessors and two reported copy engines. The recording used CUDA 13.4 and driver 615.78.08. Clock locks were unavailable and the clock CSVs sample the device throughout each acquisition.

Step 0 PCIe used pinned host memory, 1 MiB tiles and CUDA graph event timings in nanoseconds. In the two-stream graph, independent host-to-device and device-to-host transfers can overlap once dependencies are met.

The async-copy paths use one warp and count cycles. Step 0 copies 512-byte tiles through a runtime loop and checks the shared data. Step 0B generates a kernel for each distinct schedule. Its main sweep commits four 512-byte copies per tile and checks one word from each vector loaded into registers.

The C++ template `wait<K>()` emits `cp.async.wait_group` with a literal depth from 0 to 7. At eight pending groups it waits before issuing the next copy. The archived SASS record lists what the GPU machine code does in each timed interval.

Each path discarded 100 warm-up runs and recorded 31 shuffled samples. The judge computes a median per probe, then fits the queue model with exact fractions on 36 preset rows. The remaining 186 probes score the fit.

A pass needs median absolute relative error at most 5% and zero cases where a strictly faster prediction takes over 3% longer than its peer. Step 0B also requires more than 150 strict comparisons. The diagnostic runs have no weight in the fit.

Step 0 keeps its raw JSON timings. The Step 0B `timing_samples.csv` files keep every cycle count in compact text. Each shuffled row stores one round in launch order. Each repeat row stores 31 consecutive samples for one kernel.

The replay fits the shuffled medians and checks the repeat medians, per-probe predictions, ranking pairs, speedups and isolation results against the included records. `exact_scores.json` in each step stores the fitted fractions.

## Build and inspect the benchmarks

`make cuda` builds the CUDA sources for `sm_86` under `build/`. `make audit` checks the generated instruction order, copy and load widths, and literal waits with `cuobjdump`. Both targets run on the CPU. GNU Make 4.3 or newer is needed for the grouped source targets.

To acquire new measurements, use the RTX 3080 Laptop GPU on an idle device and run the executables from their respective build subdirectories. Set `SM86_CALIBRATION_ACQUIRE=1` for each invocation.

In `build/step0`, the calibrator accepts `cp`, `dual`, `serial` or `h2d`, and `wait_control` takes no arguments. The executables in `build/step0b` and `build/isolation` each write a fresh `samples.csv` in their working directory.
