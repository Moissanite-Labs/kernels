# Packed hybrid inference

This study packs inference state transitions into fixed-width records and checks every byte on CPU. It includes a Python reference, device kernel sources, a dispatch path and a standalone verifier.

## Verify

```sh
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_hybrid_kernel_abi.py
CUDA_VISIBLE_DEVICES="" python3 -I -B hybrid_inference_kernels.py --mode cpu-verify
sha256sum -c SHA256SUMS.txt
```

The verifier corrects 640/640 single-bit faults, rejects 204,480/204,480 double-bit faults and 160/160 undo corruptions, and checks 65,536 graph lookups, 4,835 guard reports and eight expansion widths. Three isolated interpreter modes produce byte-identical stdout, empty stderr and no bytecode caches.

**NO_FORCED_LINK:** GPU benchmarks are unrun pending dedicated hardware execution. All verified results are exact CPU bit-parity. Device compilation, hardware parity, register use, throughput, energy and model quality remain unmeasured.

The [specification](HYBRID_INFERENCE_KERNEL_SPEC.md) records the guarded hardware protocol. The [receipt](HYBRID_KERNEL_RECEIPT.md) records the CPU evidence, and the [falsification review](RECURSIVE_WHY_PEEL_HYBRID_KERNEL.md) states where each claim stops.
