# Can a local correction improve the next prediction?

These experiments test whether a compressed projection, a rounded value cache or an early prediction carries enough information to correct its own error. The [measurements](RESULTS.md) compare each proposal with a simpler rule and controls that break the learned alignment. Every comparison uses the same held-out inputs within a round.

## Replay the evidence

Run `./reproduce_cpu.sh` from this directory with a standard interpreter supporting version 3.12 or later, a shell with arrays and the usual checksum utilities. The script checks the manifest, hides the GPU and compares three executions byte for byte. It writes [the summary](results/summary.json) to standard output. An exit code of zero means the records agree, including any failed hypotheses.

The replay integrates the power trace between each pair of clock readings. It checks bracket samples, window averages, rotation order, emitted counts, per-query accuracy, paired medians and [decision rules](src/decisions.py). The stored losses and predictions support arithmetic replay. Rebuilding activations, fitted parameters or graph outputs would require the external inputs and device.

In each text record, `observations` and `windows` give raw negative log likelihood (NLL), fitted NLL, teacher divergence (KL) and agreement, in that order. Each window stores means. Perplexity (PPL) is the exponential of pooled NLL. Agreement counts identical first choices. Each arm fits its own inverse temperature by 22 validation bisections on [0.25, 4]. KL and agreement use unscaled scores.

For each control, `vectors.windows` subtracts that control from the primary in the same order. The other vectors give primary divided by control in round order for latency, speed and work per joule. Each median uses its own vector. `changed_ids` counts differing greedy positions. The depth records store paired losses, choices and available flags in query order. Repeated rounds check equality against the first.

The input record gives frozen digests in design, shell and experiment order. Source digests refer to the executed copies. The review copy uses neutral filenames, separates decision code, resolves the small checkpoint by revision and omits unrelated entry points. Compressed traces retain their original sample rows. No weights are included.

## Projection output

The reference streams BF16 projections before the compressed network loads. At the last down projection, the fitting target is the reference product on the same compressed input. The original four recurrent passes stay fixed. On 4,096 positions a centred ridge regression retains eight output directions. The penalty is 1% of the mean diagonal. The factors and offset use BF16 at deployment.

Each window starts with ID 1. Train, validation and test use 16, 2 and 8 windows of 256 targets from offsets 32768, 24576 and 212992 in their own splits. The frozen implementation groups two windows during fitting and up to four during scoring. Decode runs one request at a time. Each of seven rounds uses 32 prompt tokens after ID 1, four untimed graph steps and 64 measured steps.

The raw projection has no repair. The gain control folds a scale clipped to [0.9, 1.1] into each output row without adding a kernel. The signed permutation reorders output coordinates and flips signs. The scrambled fit shuffles residual rows and matches the factor norm before rounding. Both preserve the mean response. Dark adds the mean residual alone. Its null shuffles coordinates and changes signs.

## Prefix values

Only the final attention layer rounds its first 192 value rows. Each row has 128 entries. Divide the larger of the row maximum absolute value and 0.000001 by seven to obtain the step. Round to the nearest step with codes from -7 to 7. Keys and later values stay fixed. Storage remains BF16, so this experiment measures no saving in cache traffic.

The 32 pilot positions start at zero and advance by six. The other 160 positions supply the target mean rounding error. A separate gain per coordinate predicts that mean from the pilot residual, with a ridge of 10% of the mean pilot variance. The correction applies to every prefix row. The uniform row average can differ from the error seen by attention.

Controls use the fixed target mean, a repeated space, a permuted mean, permuted gains, a fit with shuffled targets and matched norm, and one pooled gain. Both text experiments use random seed 411 for the nulls. The prefix experiment takes 128, 8 and 32 records of 257 IDs from offsets 65536, 32768 and 131072. Inputs 192 through 255 predict targets 193 through 256.

After an eight-token warmup per arm, eight rotating rounds time 64 greedy outputs each. Timing includes prefill and the live correction. Training the estimator and fitting temperatures occur outside those requests. Whole-stage time includes loading, setup, fitting, evaluation and teardown. The harness does not isolate the cost of each offline fit.

## Stopping after two passes

For each seed, two predictors train for two and four passes. A shared predictor weights their exit losses by 0.35 and 0.65. Training uses 400 batches of 64 histories of length 128, width 256 and 32 answers. Generator offsets are 1000, 41000, 42000 and 43000 plus the seed. Each later split has 2,048 distinct histories. Only the final query scores.

The clean embedding at a pointer is zero. After the clean check, each frozen predictor receives row one divided by 32 in row zero. This deliberately introduces leakage. Three or four hops define a hard query. The risk rule estimates the squared difference from the late logits using the first two passes and a residual variance estimate in four bins. The decision never reads the late answer.

Each policy takes the first validation score percentile from 0 to 100 with NLL at most 1.005 times that of four shared passes. Always continuing is the fallback. Nine rounds include copies, the four-byte host decision where applicable, synchronization and any remaining work. The live harness compares 16 direct results per arm and checks repeated outputs and flags.

## What can be recovered?

For an unrestricted source observed through a linear map H with additive Gaussian noise of covariance S, a functional c is exact when c belongs to H transpose applied to the kernel of S. Elsewhere in the range of H transpose its positive minimax error falls as 1/n over independent records. Outside that range the worst-case error is unbounded. Repeating a deterministic rounding adds no new observation.

A projection can discard a direction that the reference still uses. One attention output hides changes orthogonal to its attention weights. Equal early states can lead to different late answers. In each case calibration can lower average error without identifying an individual missing value. The pilots add observations from before rounding.

For an invertible H and uncorrelated signal and noise with nonsingular signal and observation covariances, the Wiener filter strictly beats direct inversion if and only if noise covariance is nonzero. It strictly beats the raw observation if and only if noise covariance differs from (I minus H) times signal covariance times H transpose.

Covariance weighting gives no strict gain for a template already aligned with a noise covariance eigenvector. Cancellation of nonzero gains at individual nodes leaves errors specific to a pair of nodes and thermal noise. Independent measurements of a static quantity have diminishing returns from the first look. For a moving target, uncertainty can rise. A noise floor alone gives no stopping rule.

Multiple views identify the whole source only when their common kernel is trivial. Finite views can still miss directions in a continuum. Magnitude alone can hide a pure delay as well as zeros that change phase. Neither precise phase ratios nor a channel capacity bound certifies reconstruction. The three tests make no claim about physical phase recovery or historical calibration methods.

## Board measurements

Uncontrolled laptop. GPU board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

One 8 GiB SM 86 board ran the stages serially. NVML polling targets 100 Hz. Each timed interval needs 90 to 110 Hz and at most 50 ms between interior samples. Clipped trapezoids give board joules. Polling can repeat sensor values and miss short peaks. The sampled ceiling is 5,939 MiB. Teardown requires zero live tensor bytes, then less than 50 MiB and 0% utilization.
