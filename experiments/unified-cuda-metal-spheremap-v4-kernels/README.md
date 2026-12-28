# SphereMap v4 projections and signed attention

This kit lets inference engineers multiply packed weights by one or more vectors and check each output. It includes a CPU reference, two device implementations and a proof of the integer rules used for packing and memory access.

## Reproduce the checks

Run from the package root with the tools in `requirements.conf` already installed. The parent directory must be writable for a temporary build. The script verifies all file digests, runs CPU tests with and without sanitizers, compiles device code for two targets and replays the proofs. It keeps device execution disabled.

```
./reproduce.sh
```

| Check | Local evidence |
| :-- | :-- |
| Ordered projection | 1,028 cases, 110,593 outputs, zero bit differences against unpacking followed by single precision fused multiply and add |
| Projection error | Worst relative L2 error of 6.51 × 10⁻⁷ against a double precision decoder and dot product |
| Attention | 300 cases, 211,878 outputs, maximum absolute error of 2.98 × 10⁻⁸ |
| Early exits | All 3,038 early decisions agreed with the full 22 steps. Another 277 reached the limit. |
| Packed inputs | Rejected 6,368 single bit changes, 47 malformed packets and 15 invalid arguments |
| Device arithmetic on CPU | 6,936 outputs from the row kernel and 8,240 from the shader helpers matched bitwise |
| Code generation | Both discrete targets compiled. The unified memory compiler was unavailable. |

The [CPU log](results/cpu.txt) gives both runs. Each projection case measures the norm of the error divided by the norm of the reference output, across all rows and inputs in that case. A zero reference requires zero error. This is a test of arithmetic on decoded weights. It gives no bound on the error introduced when choosing the codes.

The [compiler log](results/compile.txt) records the targets, instruction counts and exit codes. Neither device ran locally. The two validation guides describe the remaining checks on hardware. CPU replay substitutes arrays for lane exchanges and cannot test device barriers, matrix instructions or compiler rounding.

## Use the projections

For a matrix with R rows and K columns, supply B contiguous input rows of length K. The output has shape B by R. The fused path decodes a tile once per output row and uses it for every input vector. Each accumulator visits columns in ascending order. Use finite inputs with representable intermediate results.

```cpp
#include "src/cpp/projection.hpp"

auto weights = sphere::sample(32, 192, 4, false, 173);
sphere::Floats input(2 * 192, 1.0f);
auto y = sphere::project(weights, input, 2);
auto reference = sphere::reference(weights, input, 2);
```

Use `sphere::parse_lut(bytes)` for an existing fixed width packet or `sphere::parse_w80(bytes, rows, cols)` for a folded packet. The constructors accept code indices and tables. Fitting those codes to floating point weights lies outside this kit. Validate the original packet before passing its planes to a device kernel.

### Fixed width packets

The 24 byte header starts with `SM4A`, a width byte of 3 or 4, a zero mixed flag and a 16 bit group size of 64. Four 32 bit fields give rows, columns, seed and CRC32. The checksum covers the first 20 bytes and the body. Fields use little endian order. K must be divisible by 64.

Each group has one 16 bit header in the first plane. The second plane holds 24 or 32 bytes per group in row order, low bits first. Including the group header gives 3.25 or 4.25 bits per weight. Eight 3 bit codes occupy three bytes. A run of 32 spans three 32 bit words without padding.

For header bits 0 through 8 take mantissa m. Bits 9 through 13 give exponent e. Reject 31. The gain is `(m + (e ? 512 : 0)) × 2^(max(1,e) - 24)`. Bit 15 selects adjacent polar coordinates over scalar levels. The polar index is `lo | (hi << width)`. Bit 14 selects a 64 point Hadamard transform before scaling.

The transform combines sums and differences at distances 1, 2, 4, 8, 16 and 32. Divide by eight and apply the sign of each column. Draw one 32 bit MT19937 word per column from the seed. Odd words give +1, even words give −1. All rows share the signs. The host supplies the same rounded scalar and polar tables to each backend.

### W80 folded packets

W80 stores a pair in the sector x ≥ y ≥ 0. A seven bit index selects one of 80 centres shared by P consecutive pairs. Each pair adds a swap bit and two sign bits, in that order. Apply the swap before restoring the signs. Reflections and swaps preserve the radius, so normalising a nonzero pair gives its direction.

The packet starts with the 16 bit value `0x314d`, a width byte, a zero flag, a 32 bit count and a positive binary64 scale. Each centre has two unsigned 16 bit coordinates. Divide by 65,535, multiply by the scale and round to single precision. The bitstream starts at byte 336. Its final unused bits are zero. A 32 bit FNV-1a checksum covers all preceding bytes.

| Count | P for width 3 | P for width 4 |
| :-- | --: | --: |
| Below 10,000 | 6 | 3 |
| At least 10,000 | 3 | 2 |

The flat count must equal R times K and be divisible by 2P. A group can cross a row boundary. The payload costs `(7 + 3P) / (2P)` bits per weight before framing, the dictionary and byte rounding. These packets use a different header from the fixed width format.

## Signed attention and the clock

Pass `loxo::Head` to `loxo::attention`. Queries, keys and values each have shape N by D with adjacent real and imaginary components. Each of the D/2 planes has its own beta and omega. The device kernels accept even D from 2 to 64. Use a fixed positive position unit of 64 for the supplied examples.

For query i and source j, set t = (i − j) / unit. Loxo-Rel rotates the key by omega times t and scales it by exp(−beta² t). Reversing the lag reverses the rotation and inverts the gain. The host limits beta² times the largest absolute lag to 60. The score is the query dot the transported key divided by √D. Values stay in their original frame.

Online softmax keeps a running maximum, a weight sum and a weighted value sum. When the maximum rises, multiply both sums by the exponential of the old maximum minus the new one. This avoids storing an N by N score array. The CPU accumulates in double precision and returns single precision values.

With gating disabled each query reads every source. This kit uses ClockGate to choose one of three source groups. A winner w allows j = w, w + 3, … below N. Gated runs require N ≥ 3. This routing choice changes the attention mask. It does not approximate a dense softmax by stopping partway through a row.

Each query supplies two initial triples, two anchor triples and two keys as 14 unsigned 32 bit integers. Each positive triple sums to 16,384. Each key is 1 or 2. At zero based step s, row r becomes its anchor times 4^s plus key r times old row zero plus (3 − key r) times old row one.

Take the first maximum in row zero. Stop when its lead exceeds three times the largest row sum of absolute changes, comparing the new state with four times the old state. Otherwise run up to 22 steps. The test computes all steps independently and compares labels before comparing attention outputs.

## Shared memory and proof scope

Each tile holds 32 rows of W words. A word has four bytes. One write issues up to 32 contiguous logical columns of a row. One read issues a fixed column across rows. The simulator counts distinct words per bank, allows repeated reads of one word and rejects duplicate stores.

For W equal to 32 or 64, row r and column c use word `r × W + (c XOR r)`. Other tested widths use `32 × c + ((c + 13r + phase) mod 32)`. This places each column in its own set of 32 words. It also accommodates incomplete final panels without padding. The multiplier 13 is coprime to 32.

The Bronze Dial phase at tile t is `floor(32 × (t mod 29) / 29)`. The period comes from the Lucas sequence starting with 0 and 1 and adding the last two terms. The greatest common divisor of 377 and 233 − 1 is 29. The phase shifts the placement without changing uniqueness.

The [bank simulation](results/banks.csv) covers both slots and all phases. It found zero extra bank cycles in 11,136 waves at widths 32 and 64 and 38,512 waves at widths 24, 48, 96 and 144. The unswizzled control needed 522,000 extra cycles. These counts apply to the stated word transactions. Actual device bank behaviour and arbitrary gathers require separate checks.

The discrete kernel stages four groups per tile, giving 32 words for LUT-4 and 24 for LUT-3. A warp copies the next tile while consuming the current one. It waits for pending copies and synchronises before reading, then synchronises again before reusing a slot. W80 reads variable length groups directly.

The [proof report](results/proofs.txt) lists every theorem and its axiom check. The proofs cover both packing directions, XOR on five bits, an affine permutation for any positive modulus and coprime multiplier, and disjoint buffer addresses. The proof checker verifies integer statements. Floating point accuracy, memory ordering and device execution have separate tests.

## Bandwidth estimates

The [36 estimates](results/roofline.csv) give ideal tokens per second for one input stream. A packet contains one billion logical weights. Dense cases read all eight or fourteen packets. The sparse case reads three of 35. The calculation includes group headers, packet overhead, dictionary bytes and padding. It uses exact fractions until the final display column.

The assumed peaks are 760, 4,800 and 400 decimal GB/s. Available capacity is 8 GiB, 141 decimal GB and 64 GiB respectively, less a 2 GiB reserve on each. With uniform routing the expected missing fraction equals the uncached fraction. Round the missing bytes up. A miss adds a host transfer at 24 GB/s and a local write. Unified memory requires the full set to fit and skips that transfer.

Divide the bytes read and written by local bandwidth for local time. Divide the missing bytes by link bandwidth for transfer time. Serial service adds those times. Full overlap takes their maximum. These ceilings exclude computation, activations, key and value caches, routing overhead and transfer latency. They are estimates for the stated traffic assumptions.
