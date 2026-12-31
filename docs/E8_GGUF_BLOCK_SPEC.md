# E8-12 and E8-15 GGUF block specification, version 1

[Public C11 API](../include/e8_gemv.h) · [Fused kernel](../cpu/e8/gemv.c) · [Measured results and 5% gate](../receipts/e8/results.md) · [Lean statements](../lean/E8Gemv.lean)

This is a little-endian [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) storage profile for the cost-capped E8 matrices in the Wave 1 `e8-wishart-strataflux` study. It preserves the packed rows, binary32 scales and sorted override stream. An E8-aware loader must bind the components to one logical matrix. Stock readers can open the component tensors. Stock inference engines require an operator integration.

## Container

Use standard [GGML tensor types](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h). The profile reserves no new GGML enum. For logical matrix name `P`, use an ASCII identifier of at most 55 bytes with unique component names. Write standard model metadata including the architecture, `general.quantization_version` (UINT32, 2) and `general.alignment` (UINT32, 32). The small standalone examples use architecture `silikernels`. Add the following metadata, replacing `P` with the identifier.

| Key | Type | Value |
|---|---|---|
| `silikernels.e8.version` | UINT32 | 1 |
| `silikernels.e8.P.bits` | UINT32 | B = 12 or 15 |
| `silikernels.e8.P.columns` | UINT64 | K, positive multiple of 8 up to 65,536 |
| `silikernels.e8.P.escapes` | UINT64 | S, number of COO records |

Let M be the positive row count, M·K ≤ 2³²−1, S ≤ M·K and D = ceil(B·K/64) bytes per row. Dimensions below are in GGML order, fastest first. I8 stores raw bits, including values above 127. Set A(n) = 32·ceil(n/32). Offsets relative to the aligned tensor data region are shown for a group starting at aligned offset T.

| Name | Type | Dimensions | Offset | Actual bytes |
|---|---|---|---|---:|
| `P.e8.codes` | I8 (24) | [D, M] | T | MD |
| `P.e8.scale` | F32 (0) | [M] | T + A(MD) | 4M |
| `P.e8.coo` | I8 (24) | [8, S] | T + A(MD) + A(4M) | 8S |

Omit the last tensor when S = 0. Pad the header and each tensor to 32 bytes with zeros. No alignment gaps occur between rows, packets, or COO records. The group occupies A(MD) + A(4M) + A(8S) bytes plus its directory and metadata. The payload cost used for rates is M(D+4) + 8S, excluding container padding, the shared codebook and runtime state. The cost policy chooses S = floor(86·M(D+4)/800000), at most 0.086% extra bytes. The format can represent denser overrides.

Before binding, check version, shapes, types, file bounds, nonoverlap, alignment, and all length products in checked wide arithmetic. Convert little-endian fields to native values. Use typed, properly aligned arrays for the C interface and copy fields with `memcpy` when needed. Call `e8_validate` with the actual available byte count for codes and element counts for scales and records. It checks all ranks, padding, Q8 grids, and strictly increasing in-range positions. All GEMV entry points assume successful validation and immutability.

## Packet and dictionary

Each row contains K/8 unsigned ranks. Rank j selects eight consecutive weights starting at 8j. Append its B bits least significant first at bit jB of the row, low bit first in each byte. Unused high bits in the last byte must be zero. A 64-weight packet is exactly B bytes. One scale applies across the whole row.

Enumerate signed integer vectors y of length eight with all coordinates of the same parity and sum divisible by four. Concatenate the following groups in order, signed lexicographic ascending within each group. Norm is the sum of squares of **doubled** coordinates and peak is the maximum absolute coordinate.

| First rank | Norm | Peak filter | Count |
|---:|---:|---|---:|
| 0 | 0 | any | 1 |
| 1 | 8 | any | 240 |
| 241 | 16 | any | 2,160 |
| 2,401 | 24 | = 4 | 1,344 |
| 3,745 | 40 | = 6 | 224 |
| 3,969 | 64 | = 8 | 16 |
| 3,985 | 24 | ≠ 4 | 5,376 |
| 9,361 | 32 | any | 17,520 |
| 26,881 | 48 | = 6 | 4,480 |

E12 uses ranks 0–3,984. E15 uses 0–31,360. Reject all remaining codes. The signed int8 dictionary in rank-major order has SHA-256 `7a3d547ff1493b12507f88d4d7fb5a2976e270aba94552e5e9e1310ae64d811c`. The in-memory dictionary adds 8 to each coordinate and uses 250,888 bytes, of which E12 addresses the first 31,880.

[Example writer](../verify/e8_gguf.py) first-row packets for ranks [0, 1, 240, 241, 2400, 2401, 3983, last valid rank] follow.

```text
E12   00 10 00 f0 10 0f 60 19 96 8f 0f f9
E15   00 80 00 00 3c 20 1e 00 96 08 4b 3c 3e 00 f5
```

For row i the binary32 scale is s/256 with integer 1 ≤ s ≤ 20,000. Before overrides the reconstructed value is s·y/256. Each 8-byte COO record has a little-endian uint32 position iK+j at offset 0 and binary32 absolute replacement v/256 at offset 4, with integer |v| ≤ 2²⁰. The position sequence is strictly increasing. Applying an override adds the difference between the replacement and the original base weight times the corresponding activation.

## Fused execution and exactness

Initialize a shared `e8_book` once with `e8_init`. Supply nonoverlapping immutable inputs and M writable doubles. The activation x is a signed integer tick with real value x/32. Use `e8_gemv` for signed bytes or `e8_gemv16` for signed words. Choose the wider call whenever a tick does not fit in a byte. Neither entry point clips or quantizes input. The output numerator over 8192 is

```text
s · (sum((y+8) · x) − 8 · sum(x)) + sum_COO((v − s · y) · x).
```

The [SIMD implementation](../cpu/e8/simd.h) uses two overlapping 64-bit little-endian loads at packet offsets 0 and B−8. Shift the second right by 64−4B. From each resulting word extract four B-bit fields at shifts 0, B, 2B, 3B. Eight independent 8-byte LUT reads feed two AVX2 vectors or one AVX-512 vector. This avoids a hardware gather on the byte path. Each full packet uses either two AVX2 or one AVX-512 pair of `vpmaddubsw` and `vpmaddwd` operations, or one VNNI `vpdpbusd`. The AVX-512 loop unrolls two packets with independent accumulators. The AVX2/FMA target uses integer products. There is no floating-point contraction in the dot.

The byte path has no rank-dependent branch. A scalar loop handles at most seven remaining ranks. The shared AVX2 wide path broadcasts a packet into two shuffle lanes and selects consecutive bytes starting at floor(jB/8) for j = 0…7. E12 windows all use two bytes. E15 uses 2,3,3,3,3,3,3,2. Zero-extend each window, right-shift by jB mod 8 and mask to B bits. Gather eight qwords, subtract the bias after widening, and use signed word products. The final packet load never needs guard bytes.

`E8_AUTO` selects VNNI, AVX-512F/BW/VL, AVX2/FMA or scalar in that order on x86-64 GCC/Clang builds. A forced unavailable path returns false. All enabled SIMD choices use the same AVX2 wide path. Compile with `E8_PORTABLE` for scalar only. OpenMP partitions contiguous rows and binary-searches each worker's first escape. Without OpenMP request one thread. Work is linear in MK + S plus O(T log(S+1)) for T workers. No dense row or per-matrix expanded index is stored.

Pair magnitudes are ≤ 2·16·128 = 4096. Even the entire biased byte sum is ≤ 2²⁷ in magnitude. The word path widens after at most 4,096 products per int32 lane, each ≤ 2¹⁸. The scalar path accumulates in int64. Even charging a base product, its cancellation and a replacement at every coordinate, the Q13 numerator is bounded by 65,536·(2·8·20,000 + 2²⁰)·32,768 < 2⁵³. All scales, products and sums are exact in binary64 under default IEEE round-to-nearest semantics.

[Lean 4.36.0](../lean/E8Gemv.lean) proves the pack and lookup identities for both schedules, grouped dot reduction, bias, scale, distinct overrides and magnitude budgets. The combined result is equality of integer numerators for any number of complete packets, any valid ranks and any shared signed table. The [audit](../lean/e8_gemv_audit.log) covers the pure-Init theorem modules. Its standalone tool uses Lean metaprogramming for dependency and syntactic Prop-binder checks. C execution, scalar tails, ISA semantics, compiler output, the particular LUT enumeration, binary64 behavior and file parsing are outside the proof. [Independent tests](../verify/e8_oracle.py) enumerate signed orbits and compare complete binary64 encodings against integer dots.

## Measurement protocol

[Raw timings](../receipts/e8/samples.csv) · [All rates, ratios and gate results](../receipts/e8/results.md) · [Benchmark source](../cpu/e8/bench.c)

* **Host.** Core i9-11900H, 8 physical cores, 16 hardware threads, 24 MiB LLC, Linux, GCC 16.2.1, CPU only. One thread or eight OpenMP workers on logical CPUs 0–7, one per physical core. The dispatch unit uses baseline C11 with target attributes. Benchmark and comparators use `-march=native`. All use `-O3 -Wall -Wextra -Werror`. Peak benchmark RSS was 273,380 KiB.
* **Data.** Synthetic SplitMix64 streams seeded with 20261211 + K. Uniform signed byte activations in Q5, uniform legal ranks, Q8 row scale ticks 1–256, random absolute COO values and one position in each of S disjoint intervals. The four main shapes use the full cost cap. This stresses the full LUT. There is no retraining, calibration or accuracy comparison. The scalar comparator is this port's integer decoder. Its input type and arithmetic differ from the earlier binary64 loop.
* **Timing.** Each CSV row stores 15 raw sample durations in nanoseconds from `CLOCK_MONOTONIC_RAW`. Use the median. Every GEMV sample starts with an untimed call. Warm repeats the same tile until at least 8 MiB of logical work has been issued. Each tile fits in the LLC and may hit private caches. Cold walks distinct byte-identical copies totaling at least 64 MiB, each once, after `clflushopt` of every 64-byte line and a fence outside the timer. This evicts the packed weights including scale and COO. The shared LUT, activation vector and output buffer are reused. Parallel launch, bias preparation, decode, product, reduction and overrides are timed. Allocation, encoding, validation, eviction and checking are excluded. The last output of each timed sample is compared bitwise to the reference.
* **Rates.** Effective GB/s = payload bytes × calls / ns. The tok/s proxy = MK × calls × 10⁹ / (130,550,000 × ns). This assumes one weight pass per token and omits other model operations. Baselines count stored padding and use logical MK. Neither metric includes dictionary traffic, instruction fetches, activations or writes. The read reference sums uint64 values. The libc copy reference reports both payload and twice payload for read plus write. Both use 4 MiB warm and 96 MiB per array cold, with checksums or byte comparisons. The cold read median is an empirical reference on a shared laptop. Concurrent work, thermal throttling and frequency changes can reverse warm/cold ordering or put other kernels above that reference. These are elapsed times without memory-controller counters.
* **Comparators.** [Local implementations](../cpu/e8/baselines.c) consume the same x/32 and emit binary64. INT2 uses four little-endian two-bit levels per byte (−3, −1, 1, 3) and a binary32 row scale. [GGML block definitions](https://github.com/ggml-org/llama.cpp/blob/882b189482d5af48c62cda25280992001f4b3720/ggml/src/ggml-common.h) and [dequantization rules](https://github.com/ggml-org/llama.cpp/blob/882b189482d5af48c62cda25280992001f4b3720/ggml/src/ggml-quants.c) specify IQ2_XXS and Q2_K. The native comparators use VNNI, VBMI, BITALG, BMI2 and F16C. They time fused decode with signed-byte activations. No llama.cpp runtime or Q8_K conversion was timed. Qwen and Gemma pad K to the next multiple of 256 in the K-block formats, with zero activation ticks in padding.

| Format | Bytes per 256 weights before row overhead | Extra cost | Main decode work |
|---|---:|---|---|
| E12 | 48 | 4 B/row + 8 B/escape | 32 rank lookups and four 64-byte dots |
| E15 | 60 | 4 B/row + 8 B/escape | same count, larger LUT |
| INT2 | 64 | 4 B/row | multishift, mask and four dots |
| IQ2_XXS | 66 | K padding | 32 grid reads, parity signs, subscales, half scale |
| Q2_K | 84 | K padding | extract two-bit planes, 16 scale/min pairs, two half scales |

### Equal-byte check

The fixed-shape table answers how fast each matrix runs. The [matched panels](../receipts/e8/results.md#equal-byte-gate) instead hold K, exact payload bytes, calls, threads and cache condition fixed. They vary M, so denser encodings process more weights. COO counts are chosen within the cost cap to make payloads identical. Each panel rotates competitor order each sample. The check compares median elapsed **time**, including GEMV, against 1.05 times the comparator median using integer nanoseconds. All 64 checks must pass for a global pass.

**The 5% target failed.** E12 passed 12/16 and E15 passed 13/16 against IQ2_XXS, including all 16 cold comparisons combined. Both passed 0/16 against Q2_K. Even at equal bytes, E8 performs dependent dictionary reads and extra dot products. Q2_K works on bit planes without a rank LUT. The timings alone cannot apportion the gap among these costs. On the original four shapes, eight-thread cold VNNI measured 11.429–13.111 GB/s (59.1–67.8% of the 19.324 GB/s read reference). The maximum observed bandwidth is workload-dependent.

## Reproduction

From the repository root, on a CPU with the benchmark ISAs and CLFLUSHOPT, run the following. Set `E8_ENV` to match a different CPU topology if needed. The verification target requires the named SIMD paths. The portable library can be built separately with `make build/libe8_portable.so`.

```sh
export CUDA_VISIBLE_DEVICES=""
make verify-e8
make sanitize-e8
make formal-e8
make bench-e8
sha256sum -c receipts/e8/SHA256SUMS
```

`verify-e8` runs isolated Python in three modes, checks the archived timing arithmetic and report, compares the scalar and dispatched builds to the independent oracle, and requires each compiled mutant to trigger its intended failure. Reproducing the archived report is independent of passing the 5% performance limit. `make gate-e8` enforces that limit and is expected to exit nonzero on these measurements. `bench-e8` generates fresh timings under `build/` without changing the archived receipts. `formal-e8` holds the shared lock throughout the Lean build, fresh replay and audit. The standard-library example writer is included in verification. An optional independent container readback with gguf-py 0.19.0 checked all four example files, dimensions, types, alignment and raw data.

```sh
uv run --isolated --no-project --with gguf==0.19.0 python -I -B verify/e8_gguf.py --reader
```

For the optional [direct compatibility test](../tests/e8_compat.c), run `make compat-e8 E8_STUDY=/path/to/e8-wishart-strataflux` with a read-only Wave 1 checkout. This links the earlier encoder and matvec, verifies the entire LUT and packed bytes, then compares both activation widths across all dispatch choices on cost-capped matrices with feedback. The standard verification suite needs no checkout.
