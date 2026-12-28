# Recurrent inference with adaptive four-bit tables

The validation ranking with scale search gave the lowest control KL of the four adaptive candidates. It keeps 29 of 231 mixer projections in eight bits. Against v3, full test perplexity changed by -0.175260, KL by -0.00976070 nats per token and top prediction agreement by +1.13223 percentage points.

Each WikiText-2 raw test window starts with token 1 and predicts up to 512 tokens with four recurrent passes. The 32 selection windows cover the first 16,384 positions of the 590 windows (301,616 targets). Only the selected candidate received the full evaluation. KL measures divergence from BF16. Top 1 counts shared predictions.

| Arm | Bytes | 32 PPL | KL | Top 1 % | 590 PPL | KL | Top 1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 8232405632 | 14.122039 | 0.00000000 | 100.00000 | 15.591947 | 0.00000000 | 100.00000 |
| v3 | 2947072704 | 14.651476 | 0.05524937 | 89.13574 | 16.095822 | 0.05541897 | 88.31892 |
| Adaptive | 2833826496 | 14.732219 | 0.06715684 | 87.41455 | - | - | - |
| Six down | 2947072704 | 14.726674 | 0.05728224 | 88.54980 | - | - | - |
| Ranked | 2949579424 | 14.484544 | 0.05475893 | 88.47656 | - | - | - |
| Ranked + scale search | 2949579424 | 14.453300 | 0.04634506 | 89.59961 | 15.920562 | 0.04565827 | 89.45116 |

The pure and six-down variants both lost to v3 on control KL. The ranked variant reduced KL but lost top prediction agreement. Testing 17 starting scales per group with the same ranked projections reduced reconstruction error by 15.466%. The first 32 windows informed this choice.

| Path | Median tok/s | Peak board MiB |
| --- | ---: | ---: |
| BF16 | 3.17390 | 4845.19 |
| v3 | 13.54951 | 3545.19 |
| v4 eager | 14.64340 | 3539.19 |
| v4 graph | 19.47092 | 3479.19 |
| Adaptive loops | Ineligible | - |

Each timed run covers 128 greedy steps after eight warmup tokens. BF16 streams 2,970 MiB per step. Replay writes to fixed cache addresses and advances the attention mask with a device cursor. The raw records contain all three interleaved trials and their board traces.

| Loop | Mean step L2 | Mean ratio | Agreed / 512 | Top 1 % | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 452.35442 | - | 0 | 0.0000 | 7.9354129 |
| 2 | 71.12071 | 0.15934 | 8 | 1.5625 | 7.5409754 |
| 3 | 129.27973 | 2.99887 | 27 | 5.2734 | 6.3461787 |
| 4 | 378.00253 | 3.82641 | 512 | 100.0000 | 0.0000000 |

Even choosing the first matching exit with hindsight saves only 1.7578% at zero flips or 2.4902% with five flips. The mean step norm rises again after loop two. Loop three has a mean logit margin of 0.764 against a mean drift bound of 30.062.

Gate calibration used 512 validation positions. The 512 test positions overlap the quality control windows. Each cell gives held-out flips out of 512, KL from four loops, mean loops and recurrent work saved in percent. The column caps apply to validation.

| Rule | 0 flips allowed | 2 allowed | 10 allowed |
| --- | ---: | ---: | ---: |
| Strict envelope | 0 / 0 / 4.00000 / 0.0000 | - | - |
| ClockGate | 0 / 0 / 4.00000 / 0.0000 | 0 / 0 / 4.00000 / 0.0000 | 0 / 0 / 4.00000 / 0.0000 |
| Margin | 1 / 0.00834665 / 3.99609 / 0.0977 | 2 / 0.0185759 / 3.99414 / 0.1465 | 7 / 0.0717418 / 3.97461 / 0.6348 |
| Entropy | 0 / 0 / 4.00000 / 0.0000 | 0 / 0 / 4.00000 / 0.0000 | 2 / 0.023707 / 3.99219 / 0.1953 |
| Residual | 0 / 0 / 4.00000 / 0.0000 | 1 / 0.0123284 / 3.99609 / 0.0977 | 4 / 0.0496943 / 3.98438 / 0.3906 |

No gate saved 10% of the recurrent work with five or fewer held-out flips. Exit tests include the output stack at every depth. The saved fractions count recurrent layers only and exclude the cost of those tests.

## Reproduction

Run `./reproduce.sh` from a fresh copy without the results folder on the original offline host. Use a new release directory. Set `SOURCE`, `PREVIOUS` and `STAGE` to select the cached BF16 snapshot, preceding packed release and new output directory outside this tree. Set `PYTHON` to choose the Python interpreter.

Set `RESOURCE_GUARD_SCRIPT` to wrap each stage with a guard script that checks available memory and board occupancy before launch; when it is unset, stages run the Python command directly.

`results/summary.json` contains the measured stages and protocol. Window sums use target count, negative log likelihood, KL and agreement count in that order. Position records contain step norms and margins. The stored thresholds reproduce each exit choice. Board readings exclude CPU and RAM. Laptop thermals were uncontrolled.

Cold reload matched the logits and losses for 2,048 targets bit for bit, all 128 greedy IDs and the chat response. Graph replay differed from eager on 0 of 128 greedy IDs.

The ordered reference covers nine four-bit projection shapes, three adapter shapes and nine eight-bit shapes. Run `src/portable.py` to check reconstruction, the linear layer and embedding lookup on the host. The package contains no model weights.
