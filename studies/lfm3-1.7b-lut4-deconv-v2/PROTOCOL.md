# Sequential fitting of LUT4 scales

Use the offline BF16 teacher at revision `f72dfe953f534820b0cbbbff63b003fd2d43ced5`. The input hashes in pins.json and results/overlap.json fix the model, packed weights, controls, calibration and evaluation sets. A uses Gaussian LUT4. v1 uses the fitted scales and final norm. S1 uses those scales alone. M2 is the frozen second Jacobi pass from S1 using local teacher targets.

## Calibration

Use 64 separate windows of 256 targets with the original batch shape. Only rows 0 through 47 enter the solves. Hyperparameters minimise forward KL on rows 48 through 55. Rows 56 through 63 select the final arm once. All comparisons use unrounded values and break ties by the order below.

GS1 starts at A. In each layer, record projection inputs under its incoming scales and all earlier committed layers. Fit the 153 projections to the original BF16 weights applied to those inputs. Commit that layer in FP16, replay it on the same input and pass only the replay output downstream. The final norm stays at A.

For each output row form Z from 64-wide group contributions and e from target minus their sum. Solve for relative gains d by Cholesky on Z'Z plus λ times the identity scaled by the squared norm of the row output divided by group count. The right side is Z'e. Use λ in {0.05, 0.25} crossed with γ in {0.85, 0.92, 1}. Clip d to ±0.25, apply γ to the update from the incoming scale and round symmetrically within 25% of A.

Also try one λ per layer at the best scalar γ. Choose between the two penalties by minimising summed squared projection error in four held folds of 12 fit windows, using clipped damped gains. Include this schedule in GS1 only if hyper-validation improves. GS2 starts from the selected GS1, reuses its penalties and takes a full second step. GS2_damp tests 0.85 and 0.92 on that second step. Keep the better damped result as a diagnostic. GS_block starts at A with the GS1 schedule and commits each group before the next, in the order input projections, output projection, feedforward gates and feedforward output.

Select BEST by minimum selection KL among M2, GS1, GS2 and GS_block. Freeze the protocol, code, pins, calibration results, slot hashes and choice before opening the test file. No test feedback enters fitting. For S1, M2, each sequential arm and BEST also evaluate the exact FP16 reflection 2A minus fitted scales, with A's norm. R is the reflected increase in KL from A divided by the absolute fitted change.

## Evaluation and decision

Wiki 2K, Wiki 16K, GSM8K and ARC-C use 8 × 256, 32 × 512, 8 × 256 and 8 × 256 targets. Require zero shared token 8-grams and 64-character spans with calibration. Record forward KL in nats per target, perplexity, window wins and 16-token greedy agreement with BF16 on the two prompt sets. Reproduce A, v1 and M2 within 1e-9 KL on every split.

Promote only if 100 times (KL of v1 minus KL of BEST) divided by KL of A reaches 3.5 points on each Wiki split and 3 on each other split. Require at least 54 of 56 strict wins over A and 48 over v1. The reflected BEST must beat A on zero of 24 short and zero of 32 long windows.

Require unchanged packed codes, zero extra bytes and inference operations, 153 changed scale tensors, finite weights, 1,304,068,752 bytes and identical cold logits over 176 blocks and 22,528 targets. Use three alternating pairs in AB, BA, AB order with B denoting BEST. Each trial warms up for 16 steps, repeats a 64-token prefill and times 128 cached greedy steps. Median paired B/A throughput must reach 95%. Integrate sampled board power over the timed interval. Energy status is UNCONTROLLED_LAPTOP_NOT_CLAIMED.
