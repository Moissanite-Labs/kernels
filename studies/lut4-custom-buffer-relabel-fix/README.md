# LUT4 custom-buffer relabel fix

This study fixes a buffer-routing defect in the fused LUT4 decode kernel and proves the fix with an exact rational oracle. The kernel is a Triton decode path for 4-bit packed weights with a 16-entry lookup table.

The shipped kernel embedded Gaussian lookup constants directly in PTX and ignored the caller-supplied LUT buffer. After any relabeling of the codebook, the fused path still read the old Gaussian levels and produced wrong outputs.

The target file lives on an open pull request branch at `studies/lfm3-1.7b-lut4-deconv-v2/runtime.py`. It is not on `main`. The patch in this directory applies against that file. A second patch targets the `lut4.py` file in the v2 model release, which shares the same affected body. See the cross-reference at the end of this document.

## The defect in one witness

For unit scales, all-positive signs, constant code 2 and input x0 = 1/8, the zero Walsh character sums 64 identical half-precision levels. The exact output is BF16(8 x -1.6181640625) / 8 = -207/128.

After swapping codes 2 and 13, the original GPU code still looked up the Gaussian level at index 13 and produced +207/128 on all 16 rows. The absolute residual was 207/64. The patched path and the CPU reference agree with the rational result: -207/128.

## What the patch changes

The patch removes the hardcoded PTX lookup and loads both nibbles from the supplied contiguous FP16 buffer. It adds a `LUT` parameter to the kernel and passes `self.lut.contiguous()` at the dispatch site.

The warp shuffle, Walsh transform, FP16 rounding of products, FP32 accumulation order, packed bytes and checkpoint layout are unchanged. Quantization still expects sorted levels. Custom LUTs remain nonpersistent buffers and must be reinstalled after each load.

## Verification results

All checks run on CPU with `CUDA_VISIBLE_DEVICES=""` using only the Python standard library.

| Check | Result |
|---|---|
| Basis witness (patched vs rational oracle) | -207/128, exact match |
| Original PTX path (negative control) | +207/128, residual 207/64 |
| Bitwise relabel fixtures | 108/108 matrices, 1,728 outputs, zero errors |
| Fixture coverage | 24 seeded permutations plus default, swap 2/13 and an edited table; zero scales and half subnormals |
| Greedy token comparison (cached decode) | 288/288 token matches, 0 mismatches |
| Median cached throughput retention | 100.217% (gate: >= 95%) |
| Median bank throughput retention | 117.455% (gate: >= 95%) |
| Legacy quantizer oddness (tie witness) | 10647/2048, documented, not changed |
| Supplemental mixed-byte test | 25 cases, 0 basis mismatches |
| Adversarial mutations rejected | 16/16 |

## Scope boundary: dense cross-path equality is not claimed

The PASS applies to the registered basis fixtures, the relabeling invariance and the median speed gates. On a dense BF16 input outside those fixtures, the CPU and fused paths still differ on 8 of 64 outputs (maximum absolute difference 0.0625).

The CPU path rounds expanded weights to BF16 before the linear operation. The fused path transforms the activation and accumulates products in FP32. These are different arithmetic orders, not a bug in the relabel fix. Do not advertise bitwise agreement for arbitrary dense inputs.

The supplemental mixed-byte test used 256 distinct packed bytes, four Walsh positions, mixed signs and scales, identity labeling and 24 permutations. It produced zero CPU or GPU basis mismatches against the exact oracle. Both CPU and GPU preserved their own results under every relabeling on the dense input. General cross-path bitwise equality fails on that same dense input.

## Files

| File | Purpose |
|---|---|
| `runtime.py.patch` | Patch for the study runtime on the open pull request |
| `lut4.py.patch` | Patch for the v2 model release `lut4.py` |
| `runtime.py` | Patched reference implementation (post-image) |
| `test_relabel.py` | Standalone CPU test: 108 fixtures against the rational oracle |
| `PATCH_CHECK.txt` | Recorded patch-application check on isolated copies |
| `verify_lut4_relabel_study.py` | Stdlib-only exact verifier (this directory) |
| `PREREGISTRATION.json` | Frozen registration for the kernel study |
| `receipts/kernel.json` | Sealed kernel benchmark receipt |
| `receipts/mixed.json` | Sealed supplemental mixed-byte receipt |
| `receipts/kernel.log` | Guarded run log for the kernel receipt |
| `receipts/mixed.log` | Guarded run log for the mixed receipt |
| `R4.txt` | Three-mode parity record (rc, stderr bytes, stdout SHA-256) |
| `SHA256SUMS` | Integrity manifest for all files above |

## Reproduce

```bash
cd studies/lut4-custom-buffer-relabel-fix
sha256sum -c SHA256SUMS
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_lut4_relabel_study.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B verify_lut4_relabel_study.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error verify_lut4_relabel_study.py
```

All three modes return 0 with empty stderr and byte-identical stdout. See `R4.txt` for the recorded hashes.

To apply the patch, check out the target branch, place `runtime.py.patch` at the repository root and run `git apply runtime.py.patch`. The patched result must match the included `runtime.py` byte for byte. To run the standalone CPU test, place `test_relabel.py` next to the patched `runtime.py` and run `CUDA_VISIBLE_DEVICES="" python3 -I -B test_relabel.py`.

## Hardware and measurement context

The sealed receipts were collected on an NVIDIA GeForce RTX 3080 Laptop GPU with PyTorch 2.15.0+cu132 and Triton 3.9.0. Power was read directly from NVML at a nominal 100 Hz with trapezoidal integration.

No idle subtraction or thermal control was attempted. Throughput ratios are paired AB/BA/AB medians. The slower third pair shows this is not a per-run guarantee. Neither the throughput nor the power numbers establish an energy advantage.

## Cross-reference

The patched file targets the runtime on open PR #82 in this repository.
