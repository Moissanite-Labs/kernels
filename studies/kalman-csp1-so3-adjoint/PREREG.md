# Preregistered protocol: Kalman CSp(1) with SO(3) adjoint

This protocol freezes the GPU experiment after CPU development and before any live run. CPU development included a seed 2303 byte pilot and seed 811 word pilots. These seeds remain in the paired GPU study. Only the complete live grid determines the verdict. Report all seeds, all failures and all nulls. Retain the first full receipt, including an interruption. Any later run gets a separate filename. The main arm is always `Kalman_CSp1_Adjoint`. There is no winner selection.

## Fixed interventions

Use scalar-first left quaternion multiplication, initial mean and variance zero, per-head scalar process and observation noise, and normalized positive projective matrix prefixes. Each word token is a right factor. Initialize trainable left transport matrices at conjugation plus independent normal noise with standard deviation 0.05. Train the observation, transport, reliability channels, frame and classification weights. The model receives four real coordinates per letter. Product labels come only from the data generator. The first letter has the most reliable absolute observation. The other letters primarily transport the estimate. Use the SO(3) adjoint for S4 and a signed left/right quaternion action for 2T, where opposite lifts have different labels.

| Arm | Byte task | Word task |
| --- | --- | --- |
| Kalman_CSp1_Adjoint | Two observers and SwiGLU blocks, no length scaling | Learned token encoder and one observer with group-specific readout |
| Kalman_CSp1_Hybrid | Same plus one width-48 local attention layer, causal window 32 | Same local layer added to the encoder |
| Control_OpenLoop_CSp1 | the baseline pure, including whitening, sigmoid contraction and inverse square root time factor | Original group adapter and pure blocks |
| Control_DiagLinearSSM | the baseline diagonal scan | the baseline group adapter |
| Control_RoPE_Transformer | the baseline causal SDPA | the baseline group adapter |
| Ablation_No_Kalman_Beta | Main with uncalibrated update rho times the rotated state plus z. Q and R projections remain allocated but inactive | Omitted |
| Ablation_No_Adjoint | Omitted | S4 only. Signed left action on a learned right frame and a bias-free linear decoder |

Match the baseline's trainable count of 139,584 to within 0.5% per arm and 0.5% maximum pairwise spread. No int8, autocast or TF32. Each seed starts from fresh weights. The word and byte tasks have distinct candidate encoders. The comparison with the baseline is a whole-model comparison. Only the matched ablations isolate the stated switches.

## Acquisition

* Use the pinned local WikiText-2 raw snapshot and exactly the the baseline filtering, window hashes, sampling and per-article validation bytes. Use 600 training articles, 60 validation articles, 60 test articles for overlap screening only. Optimize next-byte cross entropy for 192 updates of 16 sequences at length 128. Seeds 2303, 2311, 2333, training draws seed + 10000. Evaluate the same 61,440 validation targets with resets every 128, 512 or 1024 bytes. Report natural-log loss divided by ln(2) per byte.
* Word seeds are 811, 823, 827. Each arm gets the same batches of 64 and the same prefix lengths 4, 8, 16, 32, 64, 256 for 64, 48, 32, 32, 16, 16 updates respectively. Sample fresh random prefixes with seed + 10000 + 100 times the zero-based stage number. Supervise the terminal product of each prefix. Keep model and optimizer state throughout. No training above 256. Per length use seed + 20000 + 10 times length, crossing every true class with every independent replacement product once. Each of the 576 pairs has an independently sampled input and scrambled replacement, scored against the original label. No class-dependent access in the model.
* Use AdamW with global half-cosine decay and gradient norm clipping at 1. For bytes use peak 0.003, betas (0.9, 0.95), weight decay 0.01. For groups use peak 0.004, betas (0.9, 0.999), no weight decay. Use the fused optimizer on GPU. Rotate training order by seed. The curriculum is shared by every word arm.
* Use one visible RTX 3080. Measure all five primary arms in table order at length 2048, seed 2303, batch 8, resident validation bytes, forward plus cross entropy and backward, excluding the optimizer. Each compilation and gradient check precedes at least 0.5 s warmup and at least 1.5 s measurement, synchronizing after every four batches. Record tokens per wall second, peak allocated bytes and raw timestamp, board power and memory samples. Bind NVML by UUID, poll every 25 ms, require at least five readings per measurement and gaps below 0.4 s. Integrate power by trapezoids with constant endpoint extension. Use those same windows for both rates. Recompute energy from the persisted samples. Full-run energy spans first to last board reading. Its denominator counts recorded workload tokens, excluding warmups. No baseline power subtraction.
* Reserve at most 5 GiB for the PyTorch allocator. Enforce sampled whole-board memory below 6 GiB. Check an elapsed-time guard at 340 s from Python startup. Require wall time below 360 s including imports, preflight and cleanup. Clear the library workspace and allocator cache, synchronize and record live allocation. An exception, incomplete grid, nonfinite metric, telemetry failure or seal mismatch invalidates the experiment. No truncation, adaptive steps, missing-seed imputation or extrapolated timings.

## Conjunctive verdict

1. **G1** requires the rational tests, corruption rejection, CPU sequential versus tree Riccati maximum absolute error below 1e-12, FP64 gradients below 1e-11, and CPU and live Triton FP32 outputs and gradients below 1e-4. Require zero prefix and reverse leakage, exact sign equality, both readouts, boundaries and long scans through 4097 on CUDA. Preflight failure stops the run.
2. **G2** requires both main/RoPE ratios at 2048 at least 2.0 for tok/s and tok/J, valid resources, elapsed time and exactly zero allocated bytes at exit. Record nvml_avg_power_w, energy_j_per_tok, energy_tok_per_j and energy_wh_run.
3. **G3** uses positive degradation D = max(0, bpb1024 − bpb128). For each seed require D(open) positive, D(main) ≤ 0.5 D(open) and bpb1024(main) ≤ bpb1024(diagonal) + 0.02. A longer-context improvement counts as zero degradation.
4. **G4** requires all 12 group × seed × length cells. Main accuracy must be at least 90% at 256 and 75% at zero-shot 1024, at least 50 percentage points above each of the diagonal and RoPE controls, and at most 10% on its matched scrambled inputs. Compare integer hits. Known-rotation oracles and CPU pilots cannot satisfy this gate.
5. **G5** requires at least one complete negative-control effect. Either removing the adjoint costs at least 20 percentage points of S4 accuracy at 1024 on every seed, or removing Kalman gain raises WikiText-2 bpb at 1024 by at least 0.02 on every seed. Report both effects, including change in drift. A mixture of individually favorable seeds does not qualify.

The checksum manifest covers this document, executable sources and local parquet files. The launcher checks it before and after the run. CPU smoke uses shortened budgets and issues no live gate verdicts.
