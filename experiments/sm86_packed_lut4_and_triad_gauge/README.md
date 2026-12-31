# Packed projections and cartridge transfer on Ampere

Run `sha256sum -c SHA256SUMS` in this directory. The package contains source, aggregate results and board readings. WEIGHTS=0. No checkpoint, packed payload or trained executor is distributed.

## Reproduction

Use a Linux RTX 3080 Laptop GPU, CUDA 13.2 PyTorch, an SM 86 capable nvcc, NumPy, safetensors, tokenizers and nvidia-smi. `reproduce.sh` runs each stage with `python3` (override with `PYTHON_BIN`) and expects the `KERNEL_BENCH_GUARD` admission variable; set `EXEC_WRAPPER` to route stages through an external resource guard.

`./reproduce.sh` runs all stages in order. Individual stage names are `original`, `fast`, `fidelity`, `triad`, `parity` and `boundary`. Each invocation prints its new output directory. Point `OUT` at an empty directory to choose its location. Set `CACHE_MODES=hot` or `CACHE_MODES=flush` for a partial sweep.

The projection sweep tiles one 64×512 sample of Qwen2.5 0.5B layer 0 `q_proj`, not a variety of full matrices. The Qwen2.5 1.5B snapshot must also be present because `source()` steps past its entry. Fidelity uses the Qwen2.5 0.5B snapshot and the listed local snapshots for tile comparisons. All remain offline. Training uses synthetic tables.

Run `python3 -I -B verify.py` with the same environment to check the packaged measurements, or pass the output directory of a complete run. Use `--code` to check codecs and the stopping bound alone. These checks run on the CPU. Ordered-CPU parity and zero-flip stopping are enforced; the packaged results must also reproduce the recorded transfer and fidelity counts. Fresh output directories do not pin the archived task counts.

## Projection protocol

The first suite checks the original asynchronous shared memory layouts on complete and partial panels. Its folded W80 stores pair symmetries. The new signed Walsh W80 stores a direction and radial shell per four coordinates, plus a two bit residual per coordinate. They have different bitstreams.

The speed sweep tiles one real 64 by 512 Qwen query weight sample. Each 64 weights use 32 data bytes and two scale and mode bytes. Scalar-4 uses 16 levels. LUT-4 also permits polar pairs and signed Hadamard groups. W80 interleaves eight direction bytes with eight residual bytes per half group before upload.

One warp computes one row across the batch. Each lane reads 16 aligned bytes, uses a shared scalar table and reuses each decoded coordinate for every vector. The signed transform and input rearrangement run inside the timing window. Accumulators use FP32 fused multiply adds.

Every method gets 50 warmups and 256 event pairs. The hot run reuses allocations. The flush control touches 32 MiB before each pair. The event excludes that touch. Integrated energy includes it. GB/s counts useful payload, input and output once per call. It does not measure physical DRAM transactions.

The numerical reference multiplies FP32 inputs by the decoded FP32 matrix with TF32 disabled. Relative infinity error divides the maximum absolute difference by the peak reference magnitude. Pointwise error divides each difference by the corresponding magnitude with a floor of 1e-30. Vector error takes the worst relative L2 across the batch.

The parity stage reconstructs the canonical packets independently on CPU. It matches the FP32 transform, lane order, fused arithmetic and reduction tree. Dense PyTorch uses a different reduction order. The boundary stage times batches 3, 5, 6 and 7 to locate the first faster FP16 result.

Run `python3 -I -B summarize.py` for the measured tables. The optional argument is a directory containing all six stages.

## Layer interventions

A local FP32 forward pass uses causal grouped query attention, rotary positions and the tied vocabulary head. The input is the fixed text in `fidelity.py`. Each trial changes one entire attention matrix and restores it before the next trial. Projection errors exclude bias. The final vocabulary comparison includes biases and every subsequent layer.

## Transfer and stopping

Two hidden tables each contain K records. Adding K/4 to the key adds K/4 to its value modulo K. One response identifies an entire orbit. Unseen orbits have equal information gain. The writer queries each once, using K/2 probes across both tables. Arbitrary independent records would need more information.

Each seed and K trains four query maps, value maps and halt classifiers on identical random one step permutation tasks. The orthogonal interfaces are fixed. Training never sees the test tables or programs. Each test step adds a program offset to the previous prediction and reads one cartridge. Cross programs switch cartridges at least once.

Joint success requires every decoded hop to match. Answer accuracy checks the last hop. The full controller runs eight settling updates per read. The shared frame costs no calibration. The fitted frame uses the SVD of the paired anchor cross product and transforms both keys and values. Each pair costs two encoder calls. Rank deficient fits leave a free orthogonal complement.

With a fixed retrieved target v, a read updates s to 0.625 s + 0.375 v. Its logit increments therefore shrink by 0.625 per step. Let d be the current logit increment and i the current winner. No rival can close more than (max d minus d[i]) times 0.625/0.375. ClockGate requires the margin to exceed this bound plus 1e-9. Repeating the argument at each discrete hop preserves the program answer.

The L2 control uses twice the state increment norm times the same geometric factor with numerical slack. HALT freezes the first positive trained decision. The residual rule freezes at a state change of at most 0.5. Savings count active recurrent updates. Masked evaluation still launches the full batched loop, so these counts do not measure wall time saved.

## Energy accounting

The NVML readings from nvidia-smi cover laptop GPU board power only. They exclude host CPU and RAM. Samples are integrated between adjacent time midpoints. Board averages can lag short windows. Each main sweep method has a separate repeated energy interval of at least 1.12 seconds. Event energy multiplies the median event time by that average power.

Energy units count batch vectors for projections, query positions for attention, processed token positions for fidelity and full reference queries for transfer. Stage totals include setup, training or CPU codec waits where applicable. Per query training costs depend on the size of the evaluation set.
