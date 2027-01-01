# Hybrid kernel verification receipt

- Delivered the packed CPU reference, CUDA/NVRTC kernels, Triton guard, PyTorch dispatch, benchmark protocol and falsification review.

- CPU only. Device visibility stayed empty. No GPU probe, compilation, launch, timing or power reading occurred.

- All 640 single substitutions corrected and all 204,480 pairs rejected on the wrapping record.

- All 2,224 reference state/report images matched byte for byte.

- All 1,008 mask/tick inverses, 65,536 stamped lookups and 160 one-bit undo corruptions passed.

- The guard oracle checked 4,835 reports. Eight expansion widths passed 768 steps and 216 vetoes.

- Packed CPU replay covered 205,124 ECC inputs, 2,225 wire inputs, 984 tile plans and 174 graph operations.

- The three isolated invocations below and the CPU entry point exited zero with identical stdout, 0 B stderr and PYCACHE=0.

- Stdout SHA-256 was `ca5bbdf11f7303da45180843f69ac0f5cdbb957c6c52c17ba05a7d179029db41`.

```sh
python3 -I -B verify_hybrid_kernel_abi.py
python3 -I -O -B verify_hybrid_kernel_abi.py
python3 -I -B -W error verify_hybrid_kernel_abi.py
python3 -I -B -W error hybrid_inference_kernels.py --mode cpu-verify
sha256sum -c SHA256SUMS.txt
```

**NO_FORCED_LINK:** Hardware parity, register use, throughput, energy and model quality remain unmeasured.
The [benchmark protocol](HYBRID_INFERENCE_KERNEL_SPEC.md#rtx-4060-benchmark-protocol) includes the later guarded one-command run.
