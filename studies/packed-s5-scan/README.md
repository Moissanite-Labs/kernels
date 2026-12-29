# Packed S5 prefix scan

This CUDA kernel takes a row of permutations of five objects and returns the running permutation after each step. It preserves the order of the steps, so callers can use it when swapping two operations changes the answer.

## Interface

Include `scan.cuh` and call `s5::scan(in, out, scratch, rows, length, stream)`. Each device buffer holds contiguous rows. A word uses two bytes. Bits `3*i` through `3*i+2` store the image of `i` for `i = 0..4`. Supply valid permutations with bit 15 clear. The identity is 18056. For inputs `a, b`, the outputs are `a, b ∘ a`, where `(b ∘ a)(i) = b(a(i))`.

The call accepts 1 to 65535 rows of length 1 to 65536. It returns launch status. Synchronize the stream before reading results on the host.

* Through 2048, pass null for scratch. One block scans each row in one launch. Threads scan up to four adjacent words in registers. Warp shuffles combine thread totals and shared memory carries the result across warps.

* Above 2048, supply a separate buffer of `rows * ((length + 255) / 256)` words, using integer division. The first pass scans 256 words per tile. The second scans tile totals in place within each row. The third applies the preceding total on the right of each local prefix.

## When does a close undo an open?

Opening a bracket applies a permutation. Closing it applies the inverse of the matched opening. With properly nested brackets, each close restores the state just before its open. The CPU reference saves that state on a stack, so it can check the result without computing an inverse.

For each of 166 ordered pairs that do not commute, the device distinguished both orders. In the crossing sequence `a, b, inverse(a), inverse(b)`, all 166 exits differed from identity. Commuting pairs can cancel even when crossed.

The benchmark also starts from unpaired brackets. It groups events by depth in time order, pairs adjacent events at each depth and scatters the maps back to their original positions. Rows through 2048 do this and the scan in one block. Longer rows use a device-wide sort before the three scan passes.

## RTX 3080 Laptop results

At length 1024 the packed scan took 0.006533 ms for 32 rows. Forcing three passes took 0.010990 ms on the same inputs. The fastest serial implementation took 0.035664 ms. The first timed length already clears 1.5x, so these measurements do not locate a crossover below 1024.

| Length | Packed ms | Best serial ms | Packed speedup | Deep speedup | Walk speedup |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.006533 | 0.035664 | 5.459x | 2.843x | 10.359x |
| 2048 | 0.007770 | 0.077406 | 9.962x | 4.284x | 16.528x |
| 4096 | 0.015121 | 0.138262 | 9.144x | 1.124x | 4.323x |
| 8192 | 0.021284 | 0.287935 | 13.528x | 1.803x | 7.070x |
| 16384 | 0.032133 | 0.562717 | 17.512x | 2.089x | 8.371x |
| 65536 | 0.112746 | 2.210433 | 19.605x | 2.322x | 8.857x |

Packed rows draw from all 120 permutations. Deep rows open every bracket before closing any. Walk rows mix opens and closes while preserving balance. Both bracket columns include matching and use their own serial baselines. At 4096 the deep case falls below 1.5x as matching moves out of the block.

Each method gets five warmups and 25 timed batches per seed, rotating the order each round. Times are the median of the three seed medians. Wall time includes launches and completion waits. Inputs and work buffers are already resident in each method's preferred layout. Timings exclude allocation, transfers and reference checks.

The serial controls are a GPU warp with one lane per row and two single-threaded C++ loops, one using bit fields and one using a multiplication table. For brackets a fourth control pairs serially on the GPU and scans in parallel. The table lookup was fastest among these controls in every row. The extra packed control forces three passes and is excluded from the serial comparison.

[Raw nanoseconds](receipts/samples.jsonl) follow the column order in [the timing report](receipts/times.txt). The control column holds the forced scan or serial pairing. The [device record](receipts/device.json) covers the full run, including CPU checks and warmups. NVML recorded 1066.936 J over 32.41311335 s, averaging 32.9168 W. Peak sampled use was 242.9375 MiB and 1.0625 MiB remained after exit. WEIGHTS=0.

## Verification

Run `./check.sh` here with Python 3.11 or later. It checks file hashes, compares three isolated runs of the exact CPU verifier and recomputes the timing report. The CPU tests cover all 14,400 products and detect reversed composition, a wrong identity, a wrong inverse and missing carries across warps and tiles.

On the device, seeds 17, 29 and 43 gave zero wrong images across 35,203,296 parallel prefixes. Each comparison checks the entire packed word. The count includes 16,359,264 packed prefixes and 9,422,016 for each bracket workload. It excludes controls and timing repetitions. The length grid includes partial warps, partial tiles and both sides of the dispatch boundaries.

To reproduce the device run, build the benchmark with the CUDA toolkit and C++17. The measured build used toolkit 13.4 and Python 3.12.

```sh
nvcc -O3 -std=c++17 -arch=sm_86 -shared -Xcompiler=-fPIC bench.cu -o scan.so
```

Run `verify.py --library ./scan.so` with Python in an idle GPU session and save standard output to a new file. Pass that file to `score.py` to compare timings. The separate device record requires monitoring the process from outside it.

## Scope

**N0.** [Blelloch's parallel scan](https://www.cs.cmu.edu/afs/cs/academic/class/15750-s09/www/Handouts/PrefixSumBlelloch.pdf) works over finite monoids because grouping may change while order stays fixed. The warp code uses Hillis and Steele's doubling steps.

[Krohn and Rhodes](https://www.jstor.org/stable/1994127) studied how finite machines decompose. [Barrington](https://people.cs.umass.edu/~barring/publications/bwbp.pdf) showed how width-five permutation programs capture nonuniform NC¹.

**N1.** This study implements a packed two-byte S5 scan with one block for short rows and multiple blocks for long rows. It measures the dispatch boundary and checks exactly when nested and crossed pairs restore the prior state.
