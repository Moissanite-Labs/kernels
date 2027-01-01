# Unified hybrid inference architecture

This study gives kernel implementers a causal reference for protected graph queries, switched recurrent state, reversible scratch and controlled expansion. It combines four parts: an error-correcting boundary, a Sylvester ratchet guard, reversible graph scratch and block-triangular expansion. The verifier uses integer and rational arithmetic only.

## Verified reference results

| Check | Verified result |
|---|---|
| Protected single-bit corrections | `640/640` |
| Distinct double-bit rejections | `204,480/204,480` |
| Reversible trace | `65,536`-event trace with `63` boundary queries |
| Hybrid configurations | `16/16` |
| Matched state and report bytes | `112,896/112,896` |
| Wire vetoes preserving input | `441/441` |
| Full-run activity | `42` swaps + `1,056` rollback rows |
| Exact rational divisions | `9,802` |

The all-ones endpoint is 14. Growth starts at tile 22 and preserves the old trace. The three verification modes produce byte-identical stdout, 0 B stderr and `PYCACHE=0`.

## Reproduce

Run from this directory with the standard library only:

```sh
python3 -I -B verify_unified_hybrid_inference.py
python3 -I -O -B verify_unified_hybrid_inference.py
python3 -I -B -W error verify_unified_hybrid_inference.py
sha256sum -c SHA256SUMS.txt
```

The receipt records the stdout SHA-256 and the separate instrumented check of all 9,802 true divisions.

## Wire contract

The proposed logical signature is `tick(before96, port144, tape128, candidate96, report16, mask_u32)`. It uses separate before and candidate state images of 96 bytes each, a 144-byte port, a 128-byte tape and a 16-byte report. Buffers are little-endian and 16-byte aligned. The five core buffers total 480 bytes per in-flight stream.

A veto publishes only the error report. It leaves the input image and tape unchanged. Unknown mask bits, bad padding, overlap, stale ordinals and malformed records are rejected. The protected record occupies 640 bits within the 96-byte state image.

## Documents

- [Architecture](UNIFIED_HYBRID_INFERENCE_ARCHITECTURE.md): theorems, wire format and acceptance rules.

- [Recursive peel](RECURSIVE_WHY_PEEL_UNIFIED_INFERENCE.md): rejected stronger claims and remaining tests.

- [Verification receipt](UNIFIED_INFERENCE_RECEIPT.md): modes, hashes and counts.

## Scope

**NO_FORCED_LINK.** The kernel ABI is proposed. No accelerator timing or perplexity experiment was run yet. These results cover exact algebra and reference transactions, not device throughput, memory traffic, learned operand accuracy or model quality.
