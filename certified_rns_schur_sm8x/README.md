# Certified RNS and Schur kernels for Ampere+

This folder contains four Triton kernels for GPU programmers who need checked matrix products, upper negative-inertia bounds and cell classification. It ships the kernel source, an RTX 3080 Laptop receipt, two exact CPU verifiers and the supporting evidence notes.

## Contents

| File | Purpose |
|---|---|
| [Kernel source](nsorbit_certified_kernels_sm8x.py) | RNS/CRT INT8 GEMM, two-pass double-double GEMM, tree Schur inertia and cell pruning |
| [Benchmark receipt](RTX3080_SM86_BENCHMARK_RECEIPT.json) | Recorded RTX 3080 Laptop `SM_86` measurements and exact witnesses |
| [Primary verifier](verify_nsorbit_kernels.py) | Exact rational arithmetic checks using only the Python standard library |
| [Independent verifier](verify_nsorbit_kernels_independent.py) | Separate scaled-integer, characteristic-polynomial and Bernstein checks |
| [Source tomography](TOMOGRAPHY.md) | The 153-file upstream layout, kernel transfer and recorded results |
| [Transcendental gate](TRANSCENDENTAL_ULP_GATE.md) | Binary64 safe and banned library functions with reported ULP values |
| [Manifest](SHA256SUMS.txt) | SHA-256 hashes for the other eight files |

## Run the exact checks

The verifiers need only Python 3 and the staged receipt. They do not import the GPU module, use a GPU or need network access. Run them from the repository root:

```sh
CUDA_VISIBLE_DEVICES="" python3 -I -B certified_rns_schur_sm8x/verify_nsorbit_kernels.py
CUDA_VISIBLE_DEVICES="" python3 -I -B certified_rns_schur_sm8x/verify_nsorbit_kernels_independent.py
python3 -I -B certified_rns_schur_sm8x/test_rns_guard_regressions.py
```

Each verifier checks the GEMM enclosures, tree Schur certificates, cell certificates and VRAM teardown record. They also check the recorded negative-control flags, and the primary verifier exactly rechecks the first two perturbations. The two implementations share no verification code. Explicit checks remain active under optimisation, and neither verifier contains a bare `assert` or a float literal.

The optional upstream source-hash check is skipped by default. Its JSON status is `SKIPPED_NO_UPSTREAM_DIR`. To run it against a local 153-file `nsorbit` source directory:

```sh
python3 -I -B certified_rns_schur_sm8x/verify_nsorbit_kernels.py --upstream-dir /path/to/nsorbit
python3 -I -B certified_rns_schur_sm8x/verify_nsorbit_kernels_independent.py --upstream-dir /path/to/nsorbit
```

A supplied directory must contain exactly 153 files and match the recorded sorted-hash digest. A missing directory, a different file count or a digest mismatch fails the check.

Check the packaged files with:

```sh
cd certified_rns_schur_sm8x
sha256sum -c SHA256SUMS.txt
```

## Recorded RTX 3080 evidence

The receipt records an NVIDIA GeForce RTX 3080 Laptop GPU with compute capability `SM_86`. These are the supplied measurements, not a new GPU run from the CPU verifiers.

| Case | Recorded result |
|---|---|
| `64^3` well conditioned | Two-pass DD took 0.1180 ms against 0.1309 ms for naive FP64. Both RNS variants were slower. |
| `256^3` well conditioned | Naive FP64 was fastest at 0.5325 ms. RNS62 took 1.6160 ms and RNS84 took 1.6509 ms. |
| `512^3` well conditioned | RNS62 took 2.7960 ms against 3.0212 ms for naive FP64, a 1.08x crossover. |
| `1024^3` well conditioned | RNS62 took 6.2909 ms against 16.1421 ms, or 2.57x faster. RNS84 took 8.4354 ms and had a 6.97e19 times tighter median radius. |
| `256^3` cancellation | RNS had a 7.11e29 times tighter median radius than naive FP64. Naive FP64 remained faster in wall time. |
| Cell batch | 65,536 cells took 0.0864 ms, reported as 758.8M certified cells/s. |
| Negative controls | Five archived flags were true; only controls 3 and 5 exercised kernels. Controls 1, 2 and 4 are illustrative comparisons, not independent kernel-checker tests. |

Independent exact arithmetic confirms three negative directions for the archived 18 by 18 witness; the kernel API alone returns an upper bound, not equality. The separate 512 by 512 front recorded an upper-bound contribution of eight negative pivots in 15.051 ms.

NVML recorded 21.98 W mean power, 49.51 J estimated energy and 0 B allocated and reserved VRAM at teardown. The receipt marks these observations `UNCONTROLLED_LAPTOP_NOT_CLAIMED`. They are not controlled energy measurements or general efficiency claims.

## API limits and scope

The RNS path now refuses nonzero midpoint or radius entries below 2^-511, unsupported precisions outside 24–90 bits, inner dimensions above 2^17 and alpha other than +1/-1. These conservative restrictions avoid the reviewed norm-underflow and non-dyadic scale defects without claiming a new general enclosure algorithm. CRT faults reject outside explicit test injection. `n_neg` and `total_n_neg` are retained legacy field names for upper bounds; matching lower bounds are not proved. CPU guard tests do not execute the GPU kernels.

All tightness ratios use the worst-case a priori Higham radius attached to cuBLAS FP64, not measured FP64 error or a double-double baseline. The archived inputs may be exactly representable on the chosen grid. Two-pass DD is already about 1.2e14 tighter than that bound on the cancellation case, and 7.9e13 on the well-conditioned 256^3 case. No GPU replay of these code changes has occurred.

## Scope

The exact CPU checks apply to the bundled witnesses. They do not prove every input, every GPU or the full upstream Navier-Stokes certificate. They do not rederive the benchmark timings or the 512-front and 65,536-cell batch measurements. The receipt also lacks residue channels, so the CPU checks do not replay GPU residue encoding.

The GPU kernels require CUDA, PyTorch, Triton and a compute capability of at least `(8, 0)`. The transcendental table is an empirical library gate, not a proof of correct rounding.
