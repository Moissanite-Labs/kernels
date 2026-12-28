# Tile addresses and issue times

The compiler in [dial.hpp](include/dial.hpp) returns one record per tile. All addresses count 32-bit words. The default ports issue one copy and one compute stream. One compute wave reads a fixed word column for up to 32 consecutive rows, starting on a 32-row boundary. A store wave writes one aligned panel of 32 words. Each bank serves one distinct word per clock. Repeated reads broadcast. Duplicate stores fail.

## Layout

Let W be the number of words in one row. For an input index x, keep the aligned panel base and rotate its low five bits by the tag and the tile phase.

```text
tag    = x / max(W, 32)
offset = stride * tag + phase
word   = (x & ~31) | ((x + offset) & 31)
```

Use W dividing 32 or W a multiple of 32. The tag is constant inside a panel, so the rotation permutes its 32 banks. For a column, set w to min(W,32) and L to 32/w. Lane i sees bank

```text
(off + stride * floor(i/L) + w * (i mod L)) mod 32
```

Here off includes the column, tile phase and starting tag. Reducing a bank equality modulo w recovers the group from the stride inverse. The within-group term then gives the lane. Each 32-lane group is a bijection. Any subset stays collision-free. [Dial.column](Dial.lean) proves this for every stride with an inverse modulo 32. In particular 13 times 5 is 1 modulo 32.

An odd stride nearest 32/φ² is 13. Rounding to the nearest integer without that restriction gives 12. The raw comparator uses floor(32 tag/φ²) with an integer square root. The XOR comparator maps x to x XOR (tag AND 31). The linear comparator leaves x unchanged. The proof covers the specified transactions. An arbitrary gather can still collide.

### Peak cycles per column wave

Each cell gives scalar / packed INT4. One means no bank replay. [banks.csv](results/banks.csv) gives the totals. All three device labels use identical parameters to isolate the layout. They are the same experiment on three named models.

| Tile | Linear | XOR | Raw angle | Stride 12 | Stride 13 |
|---|---:|---:|---:|---:|---:|
| 16×16 | 8 / 1 | 1 / 1 | 2 / 1 | 2 / 1 | 1 / 1 |
| 32×32 | 32 / 4 | 1 / 1 | 2 / 4 | 4 / 4 | 1 / 1 |
| 64×32 | 32 / 4 | 1 / 1 | 2 / 4 | 4 / 4 | 1 / 1 |
| 64×64 | 32 / 8 | 1 / 1 | 2 / 3 | 4 / 4 | 1 / 1 |
| 128×64 | 32 / 8 | 1 / 1 | 2 / 3 | 4 / 4 | 1 / 1 |

## Timing

The Bronze Dial keeps slot t modulo 2. The phase comes from the Lucas recurrence U₀=0, U₁=1, Uₙ₊₂=mUₙ₊₁+Uₙ and g=gcd(Uₙ,Uₙ₋₁−1). Grid points are 1/g apart. The compiler projects point (t mod g)/g to its floor on a 32-position ring. The default m=1, n=14 gives g=29. Projection can repeat a phase if g exceeds 32. It changes placement, while bank uniqueness follows from the stride.

The first tile issues at time zero. Fetch of tile t+1 starts when tile t begins computation. A tile starts computation at the later of its ready time and the previous finish. End times are exclusive. The [four-tile sonogram](results/sonogram.csv) gives five beats of four clocks with 1, 2, 2, 2 and 1 active stages. [tight.csv](results/tight.csv) places a return on the consumer deadline.

A copy takes the specified latency followed by one service interval per panel. A compute wave costs its peak bank occupancy plus LUT and arithmetic ticks. The shared-port option gives reads priority and pauses copy service on those ticks. The split-port option allows simultaneous reads and writes. The event compiler advances by intervals. [The oracle](src/oracle.py) debits copy service one clock at a time.

For constant split-port fetch cost F and compute cost C, compute starts at F + t max(F,C). Adjacent slots differ and reuse at t+2 follows the last read at t. The gap is max(F−C,0) per transition. [Dial.bubbleIff](Dial.lean) proves the zero criterion. The shared-port cases use the simulated ready time including contention. The prologue, bank replays and copy stalls have separate counters.

The fast profiles use latency six, panel service one, LUT two and arithmetic four. The slow profile sets latency to 2,048. On packed 32×32 with stride 13 this gives F=2,052 and C=28. The seven transitions lose 14,168 clocks despite zero read replays. There is no real-time guarantee for either chip.

### Compile a trace

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
g++ -O3 -std=c++17 -Iinclude src/dial.cpp -o dial
./dial 32 32 8 8 24 1 2 4 13 1 14 1
```

Arguments in order are rows, columns, elements per word, tiles, copy latency, panel service, LUT ticks, arithmetic ticks, odd stride, recurrence multiplier, age and shared port flag. Use 1 or 8 elements per word. The compiler rejects fractional panels and invalid timing or layout parameters. Passing one existing output directory instead regenerates the three CSV files.

## SiliKernels

The input to the device code is a sequence of packed weight tiles. For each group of eight columns the first code occupies the low nibble. The source must already use physical panel order. Prepack once per layout and phase sequence, and pass the phase array from that same plan. The following host fragment is for the 32×32 INT4 path.

```cpp
#include "dial.hpp"
#include <vector>
void stage(const uint32_t* weights, int tiles,
           std::vector<uint32_t>& src, std::vector<unsigned>& phases) {
    dial44::Config cfg;
    cfg.tiles = tiles;
    auto plan = dial44::compile(cfg);
    src.clear();
    phases.clear();
    for (const auto& t : plan.tiles) {
        auto panel = dial44::packTile(cfg, weights + t.id*cfg.words(), t.id);
        src.insert(src.end(), panel.begin(), panel.end());
        phases.push_back(t.ph);
    }
}
```

[CUDA](include/dial.cuh) uses one warp per block. Supply device arrays for signed activations, panel words, a signed byte table of 16 values, unsigned phases and signed 32-bit output. Keep the reduction in range. For the basic kernel launch M blocks of 32 threads with `cuda44::gemm<R,N>` for M output rows. The five tested shapes use K=R times the number of tiles.

For `cuda44::imma<>`, launch M/16 blocks of 32 threads, with M divisible by 16, N=32 and K=32 times the tile count. Store each row of A in groups of four signed bytes per little-endian word. The warp loads one packed word per lane, shuffles the B codes into their fragment locations and uses the LUT before issuing four m16n8k32 integer MMA operations per tile.

The shared arrays hold two tiles. The producer groups up to eight 4-byte copies at a time. Every lane waits for its own copies, then the warp synchronizes before consuming data and before slot reuse.

The PTX rules (parallel thread execution guide, data movement and conversion instructions, cp.async.wait_group) govern completion. Do not substitute a block-wide consumer without changing the synchronization.

[Offline assembly](results/ptxas.txt) covers six instances each on sm_80, sm_86 and sm_90. The CPU checks the [fragment indices](include/fragment.hpp) against complete register coverage and a dense reference. There was no device execution. The clock model omits instruction issue costs, queue limits, prepacking, caches, occupancy, arithmetic dependencies, synchronization overhead and output traffic.

## Apple Metal

Use the [MSL header](include/dial.metal) with one 32-lane SIMD group per threadgroup, one group per output row and a 32×32 weight tile. Check the pipeline execution width and memory allocation on the target. Buffers 0 through 5 hold signed bytes A, packed words B, phases, the signed byte table, tile count and output. Dispatch no partial groups.

The default stages next-tile words in registers while the current slot is consumed. Hardware overlap depends on the compiler.

On toolchains with an existing SIMD-group event implementation, define `MATMUL_DIAL_EVENT` as its type before including the file. Its collective `async_copy` takes destination, source and word count. Its static `wait` takes one event and a pointer. This path assumes a provider for `simdgroup_async_copy`.

No private AIR symbols are declared. The [availability discussion](https://github.com/dougallj/applegpu/issues/28) describes variation between SDKs. The 32-bank and separate-port assumptions are unverified for M1 Max. The proof concerns the address model. Check the actual pipeline, memory budget and compiled code before deployment.

## Weft and OptiFab

[weft4](include/lut4.hpp) accepts an axis-0 4×4 factor of 24 bytes, with four little-endian float32 column scales followed by eight packed bytes. It rejects nonfinite scales and reserved zero codes. It returns the integer product with q=code−8. Multiply output column j by scale j outside the kernel. A per-row reduction scale cannot be pulled through that sum.

To repeat the [local codec test](results/weft.txt), set `WEFT_QUANT` to Weft's `src/weft/quant.py` and `NUMPY_PYTHON` to a NumPy interpreter before running the verifier. The CPU bridge compares rescaled results to Weft's own dequantized matrix, including zero columns. It does not replace adapter validation.

[Admission](include/admission.hpp) implements a model of deferral for OptiFab's load-control proposal. For fraction p/q, call `admit()` once per independent job. False means queue the entire job. After N offers exactly floor(Np/q) are deferred, since the retained remainder equals Np modulo q. Never drop an inner-dimension tile from an admitted product.

The tests cover all 2,144 choices with 0 ≤ p ≤ q ≤ 64 and q positive, each at 512 prefixes. The CSV reports two-slot bytes and timing for capacity planning. A deferred job count is not an energy measurement. The package makes no plant-control changes or power claims.
