# Exact small matrix products and a two-buffer tile scheduler

This package gives kernel developers 14 checked multiplication circuits, an INT4 lookup kernel and a C++17 scheduler. It compares shared memory layouts on a 32-bank model and emits the fetch and compute times of each tile.

The 4×4 integer circuit uses 49 products. The 48-product circuit needs halves. A [parity certificate](MATH.md) rules out lifting the released 47-product binary factors to integers, even after the local replacements specified below. The search found no general 48-product integer formula.

## Arithmetic results

Each row gives a working upper bound. The counts include all binary additions or subtractions in the original coordinates. A sign change is free. The three numbers in parentheses count the left input, right input and output stages. F₂ uses XOR for addition.

| Shape and domain | Products | Sums | Function in [exact.hpp](include/exact.hpp) |
|---|---:|---|---|
| 3×3, integers or F₂ | 23 | 55 (13 + 14 + 28) | `m333`, `f333` |
| 2×4 by 4×4, integers or F₂ | 26 | 81 (18 + 27 + 36) | `m244`, `f244` |
| 3×4 by 4×4, integers or F₂ | 38 | 122 (32 + 34 + 56) | `m344`, `f344` |
| 4×4, integers | 49 | 155 (40 + 41 + 74) | `m444` |
| 4×4, halves allowed | 48 | 200 (55 + 55 + 90) and four halvings | `q444` |
| 4×4, F₂, released AlphaTensor maps | 47 | 177 (46 + 46 + 85) | `f444` |
| 4×4, F₂, changed AlphaTensor maps | 47 | 169 (45 + 45 + 79) | `atgl` |
| 4×4, F₂, published C3 variant | 47 | 166 (44 + 48 + 74) | `c3` |
| Two symmetric 4×4 inputs, integers | 32 | 152 (36 + 40 + 76) | `sym32` |
| Two symmetric 4×4 inputs, F₂ | 32 | 121 (28 + 31 + 62) | `fsym` |
| Two symmetric 4×4 inputs, quarters allowed | 30 | 186 (62 + 51 + 73) and 16 output divisions by four | `sym30` |

The 177-XOR circuit saves one gate against the [178-XOR report](https://github.com/google-deepmind/alphatensor/issues/21) for the same three maps. The [166-XOR circuit](https://github.com/google-deepmind/alphatensor/issues/21#issuecomment-7689893702) uses different maps. Both comparisons use ordinary matrix coordinates. The package claims no world record.

For 3×3, 55 matches the published count. The tests prove fixed-map minima of 55 and 155 for the selected 23-product and 49-product schemes. They leave the global addition minima open. [Mathematical details](MATH.md) give the lower bounds, the restricted denominator result and the lift obstruction. [Sources](SOURCES.md) identifies the input data.

## Choose a kernel

Use the `exact44` functions with row-major arrays of `int64_t`. The checked range is signed 16-bit inputs for ordinary arithmetic and bits for F₂. Symmetric inputs each supply the ten upper triangle entries in row order, including the diagonal. Both inputs are independent. All 16 entries of the product are returned.

```cpp
#include "exact.hpp"
#include "lut4.hpp"
#include "dial.hpp"

void multiply(const int64_t* a, const int64_t* b, int64_t* c) {
    exact44::m444(a, b, c);
}
```

The dyadic functions return exact integer outputs for integer inputs. The implementation of `q444` doubles both inputs and divides each final entry by four to keep all intermediates integral. These extra shifts are implementation costs. For ordinary scalar arithmetic, compare against 64 products and 48 sums before choosing a 4×4 scheme.

[The lookup kernel](include/lut4.hpp) evaluates an integer 4×4 by packed INT4 product with zero variable multiplications, 112 table additions, 64 lookups and 48 accumulation additions. Its indices depend on the weights. That operation model differs from bilinear rank. [Integration notes](HARDWARE.md) cover the Weft wire format, SiliKernels and OptiFab.

## Bank and pipeline results

With one 32-bit word per lane and aligned groups of up to 32 rows, both stride 13 and XOR give zero bank replays on all five shapes. With eight packed weights per word, the 128×64 example takes 1,830 model cycles for eight tiles with either layout, versus 3,622 for linear. Raw golden-angle rounding takes 2,342.

After startup the two-buffer pipeline has zero consumer bubbles if fetch service fits inside compute time. The long-latency tests produce bubbles even with a bank permutation. [All 450 profiles](results/banks.csv) use explicit assumptions. No GPU was run. The M1 Max bank organization is a model assumption.

[CUDA](include/dial.cuh) includes a 16×8×32 integer MMA kernel and compiled offline for sm_80, sm_86 and sm_90. All 18 instances had zero reported spills. [Metal](include/dial.metal) includes a register fallback and an optional asynchronous event adapter. No Apple SDK was available to compile or run it.

## Replay

From this directory, use a C++17 compiler, Python 3.10 or later, Lean 4.37.1 and its matching checker. The main replay needs only the Python standard library. All scripts disable CUDA device visibility.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
sha256sum -c SHA256SUMS
./verify.sh
./search.sh
./offline.sh
```

The first script regenerates the C++ and Lean representations, checks 33,394 coefficients, compares three Python runs and replays each Lean module. Use `./verify.sh --cpu-only` for the shorter arithmetic and clock checks without Lean. The second script reproduces the bounded searches. The third needs nvcc and assembles device code on the CPU.

[Circuits.lean](Circuits.lean) evaluates every formal input basis pair. [Parity.lean](Parity.lean) checks the 520-row obstruction. [Dial.lean](Dial.lean) proves the two bank permutations, buffer safety, the no-bubble condition and the lookup identities. The [build log](results/lean.txt) lists all axiom dependencies and fresh checker passes.
