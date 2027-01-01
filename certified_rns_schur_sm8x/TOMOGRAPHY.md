# The 153-file `nsorbit` CUDA and Python tomography

This note maps the upstream numerical engine and records its transfer to Ampere GPUs. It is for reviewers who want to trace the four packaged kernels back to the 153-file source layout and the bundled RTX 3080 evidence.

## Source snapshot

The snapshot is [`tristanbuckmaster/navier-stokes`](https://github.com/tristanbuckmaster/navier-stokes), in `certificate/nsorbit/`. It contains 153 source files and 53,512 lines: 145 Python files and 8 CUDA or CUDA-header files. The package also has a separate `certificate/README.md`.

The sorted-file-hash digest is `975a6c1bd0b6abffe03e61fcf6b7a999b6915c1561ba88f05d2eb14ae652e142`. This digest hashes the sorted SHA-256 values of the 153 files. It does not hash their paths.

The package checksum covers those files plus `certificate/README.md`, with sorted hash and path records. Its recorded value is `7131b4351760b68034a461702737fdb9806077b99dd0897cb825a6e9882b777c`.

The separate certificate dataset record covers 80,670 files and 1,362,896,250,880 bytes in seven tar parts. Its `DATA/SHA256SUMS` digest is `3f7a335b84b6c7631742cacc5343dfcd11cf72f5221ff79b2b9268790b4b22c5`. Neither the dataset nor the upstream source tree is bundled in this folder.

## File architecture

The counts below cover the complete 153-file snapshot. “CUDA” includes `.cu` and `.cuh` files.

| Area | Python | CUDA | Lines | Main role |
|---|---:|---:|---:|---|
| `__main__.py` | 1 | 0 | 96 | Command entry for runs, units and releases |
| `final.py` | 1 | 0 | 868 | Final 200-bit Arb checks and package consistency |
| `adjoint/` | 7 | 0 | 1,760 | Adjoint defects, norms and second-model distance |
| `arith/` | 13 | 6 | 6,410 | Certified GPU arithmetic and backend selection |
| `assembly/` | 7 | 0 | 4,421 | Global system assembly and index checks |
| `bounds/` | 9 | 0 | 2,585 | Bernstein, Chebyshev and cylindrical bounds |
| `cells/` | 20 | 1 | 8,214 | Cell forms, leaf construction and local elimination |
| `checks/` | 13 | 0 | 8,113 | Exact front checks and planted-fault tests |
| `count/` | 13 | 0 | 3,073 | Leaf, tree, assembly and free-count drivers |
| `data/` | 7 | 0 | 1,748 | Strict readers and exact rational decoding |
| `defect/` | 5 | 0 | 2,053 | Residual and projected-defect bounds |
| `driver/` | 10 | 0 | 1,800 | Stage graph, workers, stores and data hashes |
| `elimination/` | 6 | 1 | 3,875 | Multifrontal factors and stored Schur forms |
| `exterior/` | 3 | 0 | 334 | Exterior and unresolved-mode coercive tests |
| `holds/` | 8 | 0 | 1,996 | Spline holds, covers and enclosure checks |
| `models/` | 3 | 0 | 1,279 | Cell polynomial models and exact geometry checks |
| `orbit/` | 9 | 0 | 3,268 | Symbolic defect evaluation and cell bounds |
| `plane/` | 6 | 0 | 806 | Symmetry-plane credit patches |
| `weights/` | 4 | 0 | 814 | Multiplier weights and tail enclosures |

### Arithmetic and elimination details

`arith/` contains directed-rounding arithmetic, double-double balls, short products, deterministic FMA products, RNS/CRT products and front kernels. It also contains compiler wrappers, hardware probes and range monitors.

`elimination/` contains packed indefinite factors, adaptive memory tiling, stored residue forms and the symbolic front builder. `checks/fronts_exact.py` replays sampled fronts with exact dyadic matrix arithmetic.

`cells/kernels/sampled_bound.cu` contains the 3 by 3 Hermitian minor test. `bounds/bernstein.py` supplies the polynomial bounds used by the cell-pruning transfer.

## Complete 35-stage pipeline map

The upstream driver defines 35 executable stages. “Logical” refers to the 14-stage external verification view recorded in the source snapshot.

| # | Stage | Cards | Logical | Depends on | Purpose |
|---:|---|---|---|---|---|
| 1 | `data_hash` | 0 | Preflight | None | Hash all dataset files |
| 2 | `arithmetic` | 1 | Preflight | 1 | Probe rounding and ECC |
| 3 | `format` | 0 | 1 to 4 | 2 | Check field headers and cutoffs |
| 4 | `data_checks` | 0 | 1 to 4 | 3 | Check schemas and finite values |
| 5 | `cell_suprema` | all | 7 | 4 | Bound cell quantities on GPU |
| 6 | `bounds_second_model` | 1 | 5 | 3 | Bound the second model |
| 7 | `weights` | 0 | 3 and 6 | 5, 6 | Check weights and tails |
| 8 | `holds` | 1 | 8 | 3 | Check spline holds |
| 9 | `cell_models` | 1 | 7 | 6, 8 | Certify cell models |
| 10 | `input_checks` | 0 | 7 | 9 | Check model symmetry and traces |
| 11 | `plane_patches` | 1 | 10 | None | Check plane credit patches |
| 12 | `leaves` | all | 9 | 1, 5, 10 | Build GPU leaf matrices |
| 13 | `tree_parts` | 1 | 13 | 12 | Eliminate partial trees |
| 14 | `trees` | 1 | 13 | 12, 13 | Eliminate full block trees |
| 15 | `global_leaf` | 0 | 11 | 14, 5 | Build the free-charge diagonal |
| 16 | `exterior` | 0 | 10 | 5, 7, 15 | Check exterior regions |
| 17 | `assembly` | all | 13 | 14, 15, 16, 11, 7, 5 | Run final Schur assembly |
| 18 | `count` | 0 | 13 | 17, 15, 14, 7, 16, 5 | Certify negative inertia count |
| 19 | `selftest` | 1 | Audit | Selected stages | Inject planted faults |
| 20 | `conformity` | 0 | 9 | 3, 5 | Check inter-cell conformity |
| 21 | `geometries` | 1 | 9 | 3, 5 | Check cell geometries |
| 22 | `front_check` | 0 | 13 | 14, 13 | Replay exact front dominance |
| 23 | `free_count` | 0 | 13 | 3 | Count free directions |
| 24 | `mode_rule` | 0 | 6 | 3 | Check mode truncation |
| 25 | `underflow` | 0 | 10 | 5 | Replay gradual underflow |
| 26 | `defect` | 1 | 12 | 3 | Evaluate residual defects |
| 27 | `second_model` | 1 | 12 | 3 | Measure second-model distance |
| 28 | `defect_projected` | 1 | 12 | 3 | Bound projected defects |
| 29 | `reader_check` | 0 | 4 | 3 | Cross-check stored fields |
| 30 | `adjoint` | all | 12 | 3, 26 | Evaluate adjoint defects |
| 31 | `norms` | all | 12 | 3, 26, 30 | Evaluate adjoint norms |
| 32 | `ranges` | 1 | 12 | 26, 27, 30, 31 | Check magnitude floors |
| 33 | `final` | 0 | 14 | 26 stages | Run final Arb theorem checks |
| 34 | `clauses` | 0 | 14 | 29 stages | Check the clause bundle |
| 35 | `side_conditions` | 0 | 14 | 32 stages | Close side conditions |

## Kernel and rounding strategy

Every upstream CUDA unit builds with `-fmad=false`. Workers clear variables that could enable TF32 or altered cuBLAS behaviour. They also reject bytecode caches before a run.

The hardware probe checks ties-to-even, gradual underflow and non-contracted arithmetic. It checks ECC state before and after each unit. These probes support the execution environment, but they do not replace exact certificates.

The source snapshot contains eight CUDA kernels and two Triton kernels:

1. `arith/kernels/exact_arith.cuh`, 86 lines, provides directed-rounding operations, `TwoSum`, `FastTwoSum` and `TwoProd`.

2. `arith/kernels/balls.cuh`, 466 lines, and `arith/balls.py`, 1,194 lines, provide real and complex double-double balls.

3. `arith/kernels/short_products.cuh`, 340 lines, provides the two-pass fixed-grid double-double GEMM.

4. `arith/kernels/fma_product.cu`, 212 lines, and `arith/fma_products.py`, 189 lines, provide deterministic FMA products.

5. `arith/kernels/residue_product.cu`, 536 lines, and `arith/residue_product.py`, 554 lines, provide RNS/CRT INT8 tensor-core products. The Python file contains the first Triton kernel.

6. `arith/kernels/front_kernels.cuh`, 762 lines, and `arith/front.py`, 480 lines, provide front factor and residual checks.

7. `elimination/kernels/factor.cu`, 579 lines, and `elimination/factor.py`, 1,327 lines, provide packed multifrontal elimination.

8. `elimination/stored_forms.py` contains the second Triton residue-tile kernel.

9. `cells/kernels/sampled_bound.cu`, 218 lines, provides proposal eigenvalue ranges and certified 3 by 3 minor tests.

The RNS implementation uses pairwise-coprime moduli no greater than 256. Nine redundant bits support corruption checks. Base-2^38 CRT limbs remain exact in FP64 because the modulus sum is below 2^15.

The two-pass GEMM chooses a power-of-two grid in pass one. Pass two uses Priest/Rump fixed-exponent accumulation and periodic renormalisation. The cell test uses directed-rounding interval bounds and explicit minor margins.

## Memory and streaming design

The source snapshot records about 1.36 TB of input data and about 80 TB of peak working storage on eight H200 GPUs. These figures describe that upstream system, not this Ampere folder.

The elimination engine switches between dense and packed fronts. It uses device memory, page-locked host memory and disk spill when needed. Large fronts can therefore exceed device memory.

CUDA side streams overlap panel transfers and elimination. Multi-GPU collectives use the recorded loopback configuration. Release markers and file hashes coordinate streamed leaf processing.

The Ampere transfer removes the Hopper tensor-descriptor path and its 192 KiB shared-memory requirement. It does not reproduce the upstream multi-node storage system.

## Audit boundaries in the source snapshot

The upstream notes record 23,130,175,184,996 checked transcendental values with no failure. They exclude 1,479,624 non-finite unused values with imaginary magnitude above 700.

They also record 12,179,959,356,690 checked real GEMM entries with no failure or undecided result. These are upstream audit records, not measurements rerun for this folder.

The snapshot lists 13 unchecked data limits and four unresolved upstream review themes. The themes concern Lean comparator coverage, one theorem bridge, pin-value documentation and model-label conditions. This folder does not revalidate those items.

## Ampere kernel transfer

| Packaged primitive | Upstream origin | Ampere implementation |
|---|---|---|
| RNS/CRT INT8 GEMM | `arith/residue_product.py` and `arith/kernels/residue_product.cu` | Pointer-tiled Triton INT8 dots, Barrett reduction and multi-limb FP64 CRT |
| Two-pass DD GEMM | `arith/kernels/short_products.cuh` | Explicit directed-rounding PTX and Priest/Rump grid accumulation |
| Tree Schur inertia | `elimination/factor.py` and `checks/fronts_exact.py` | Quantised indefinite factors, exact RNS residuals and dyadic dominance |
| Certified cell pruning | `cells/kernels/sampled_bound.cu` and `bounds/bernstein.py` | Directed-rounding interval minors and adaptive dyadic subdivision |

The Ampere tile configuration is `BM=64`, `BN=64`, `BK=64`, four warps and two stages. It targets the 100 KiB shared-memory limit recorded for the RTX 3080 Laptop.

The packed module is `nsorbit_certified_kernels_sm8x.py`. It accepts compute capability `(8, 0)` or later and has no hardcoded SM_89 or SM_90 path.

## Recorded RTX 3080 results

The supplied receipt is `RTX3080_SM86_BENCHMARK_RECEIPT.json`. Its sanitised SHA-256 is `0deede8467e4f06bd67ae22e21c4853857cff50eab73bdabe83289d43e35cc82`. It records driver `615.78.08`, PyTorch `2.15.0+cu132` and Triton `3.9.0`.

| Case | Naive FP64 | RNS62 | RNS84 | Two-pass DD |
|---|---:|---:|---:|---:|
| `64^3` well conditioned | 0.1309 ms | 1.5900 ms | 1.5401 ms | 0.1180 ms |
| `256^3` well conditioned | 0.5325 ms | 1.6160 ms | 1.6509 ms | 2.5631 ms |
| `512^3` well conditioned | 3.0212 ms | 2.7960 ms | 3.1336 ms | Not run |
| `1024^3` well conditioned | 16.1421 ms | 6.2909 ms | 8.4354 ms | Not run |
| `256^3` cancellation | 0.4225 ms | 1.5156 ms | 1.5075 ms | 1.8822 ms |

At `64^3`, two-pass DD was 1.11x faster than naive FP64. At `256^3`, naive FP64 remained fastest. RNS62 crossed over at `512^3` with a 1.08x speed ratio.

At `1024^3`, RNS62 was 2.57x faster and RNS84 was 1.91x faster. RNS84 also had a 6.97e19 times tighter median radius against the a priori cuBLAS FP64 Higham radius, not measured FP64 error.

In the `256^3` cancellation case, both RNS variants had a 7.11e29 times tighter median radius against the same a priori cuBLAS FP64 Higham bound. Their reported radii were bit-identical, so this case shows no precision separation between them. Naive FP64 remained faster in wall time.

The kernel recorded upper bounds of three negative directions for the 18 by 18 tree witness in 9.8875 ms and eight negative pivots for the 512 by 512 front in 15.051 ms. Independent exact CPU checks establish equality only for the archived 18 by 18 witness. The 512 by 512 front's pivot surplus was 5.00e-14, below the 1e-8 shift, and its vector-test ratio was 0.00424.

The adaptive cell witness certified the domain with 76 cells in 1.3123 ms. A separate batch of 65,536 cells took 0.0864 ms and reported 758.8M certified cells/s.

All five archived flags were true. Only NC3 (residue corruption) and NC5 (tiny negative cell eigenvalue) exercise kernels with the fault; NC1 (one-ULP comparison), NC2 (illustrative cross-row leakage comparison) and NC4 (standalone FP64 dominance margin after factor tampering) do not test kernel rejection.

NVML recorded 21.98 W mean power, 2.252 s wall time and 49.51 J estimated energy. Peak allocated VRAM was 206,701,056 bytes. Teardown recorded 0 B allocated and 0 B reserved. The power methodology is `UNCONTROLLED_LAPTOP_NOT_CLAIMED`.

## Exact CPU verification

`verify_nsorbit_kernels.py` uses exact `Fraction` arithmetic. It checks every GEMM enclosure, front dominance relation, root assembly relation and cell minor. It also computes rational Bunch-Kaufman inertia `(15, 3, 0)` for the 18 by 18 witness.

`verify_nsorbit_kernels_independent.py` shares no verification code with the primary verifier. It uses scaled integers, an independent CRT reconstruction, Faddeev-LeVerrier, Cayley-Hamilton and Descartes signs. It checks cell bounds with Bernstein control points and scanline tiling.

Both verifiers returned zero in isolated, optimised and warnings-as-errors modes. Their standard output was byte-identical across those modes and standard error was empty. Neither file contains a bare `assert` or a float literal.

The default runs check the receipt and exact witnesses without an upstream clone. They report `SKIPPED_NO_UPSTREAM_DIR` for the optional source audit. Passing `--upstream-dir` enables the 153-file sorted-hash check and reports `PASS` only on an exact match.

## Scope

These four primitives are domain-independent numerical components. Their small witnesses do not prove the full upstream Navier-Stokes certificate or every possible input. The recorded laptop timings, power and energy describe one uncontrolled run on one device.

The CPU verifiers do not rederive the benchmark timings or the 512-front and 65,536-cell batch measurements. The receipt lacks residue channels, so those checks do not replay GPU residue encoding.
