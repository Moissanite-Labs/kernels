# What a failed guess costs

The first two sections present a standalone speculative-decoding cost model; no decoder or router runtime is measured. For the model, a decoder can draft three tokens and then check them together. In this model one check costs one plain decoding step and each guess costs a quarter step. The check emits the accepted tokens plus one more. If all three guesses fail, one token costs 7/4 steps. An average over many steps can hide that first loss.

## A counter that remembers losses

Counting consecutive failures can give a misleading bound. Suppose a decoder stops after four failures but clears its counter on any success. A repeating sequence of three failures and one single acceptance costs seven steps for five tokens. The decoder never stops guessing.

Instead, let `d` count extra time in quarter steps. A normal round with `a` acceptances adds `3 - 4a`. Clamp negative values to zero. On reaching or crossing a positive limit `D`, decode normally for `R` steps, then try one guess. A failed probe starts another cooldown. A successful probe resumes three guesses with `d = D - 1`.

## The bound depends on where timing starts

Write `P = R + 1`. For an edge costing `c` quarters and emitting `n` tokens, define the excess `w = P*c - (4P+1)*n`. Assign each state a number.

| State | Potential |
| :--- | ---: |
| Speculation at deficit d | P d |
| Cooldown after j plain steps, starting at j = 0 | P (D+2) - 1 - j |
| Probe | P (D+2) - 1 - R |

Every edge satisfies `w <= potential(next) - potential(current)`. Clamping raises the destination potential. The last rejection can start at most at `D - 1`, so the extra three ticks fit in the first cooldown potential. Each plain step drops the potential by one. A failed probe earns exactly R units of excess. A successful probe has excess `-3P - 2`, which fits the drop back to speculation.

Summing cancels the intermediate values. A cycle has zero potential change, so its cost per token is at most `1 + 1/(4P)`. Repeating R plain steps and a failed probe attains the bound. This proves 37/36 at R = 8 and 69/68 at R = 16 for arbitrary repetitions. It also bounds the long-run upper limit for any infinite path because potential is bounded.

For a finite run, add at most `(max_potential - initial_potential)/(4P)` plain steps to the bound on total cost. Starting at the first cooldown step makes this term zero. Starting in speculation admits 7/4 on a first rejection. Timing from a probe admits 5/4. At time zero the excess is zero and the ratio is undefined.

[The independent oracle](audit_router.py) works backwards from a zero-length suffix. At each length it maximises edge excess plus the best suffix from the next state. Each suffix is legal from that state, so this covers every acceptance sequence without enumerating strings. The check includes every starting state and lengths 1 through 200, for D in 1, 2, 4, 9, 12, 15 and 18 and both cooldowns.

For each of those 14 settings, every tested length has a violating path from deficit zero. None does from the first cooldown step. At D = 12 and R = 8 the largest excess through length 200 is 119/36 plain steps.

## When a margin certificate works

Suppose the gap between two scores is positive and changes by exactly `gᵀδ`. For a symmetric positive definite matrix H, Cauchy-Schwarz applied to `H^(-1/2)g` and `H^(1/2)δ` bounds the squared change by `(gᵀH⁻¹g)(δᵀHδ)`. Require a strict inequality against the squared gap.

At equality a perturbation proportional to `-H⁻¹g` can force a tie. For a nonlinear score, a local gradient needs a separate bound on the remainder.

The oracle rejects singular and indefinite matrices. With H = diag(1,0), g = (0,1) and δ = (0,-3), a pseudoinverse gives zero while a gap of two reverses. Even H = I can fail in binary64. Squaring 1e-170 underflows to zero, so a change of about -1e-20 can pass a naive check at margin 1e-21. The test uses exact fractions for the decision and reproduces the floating-point error separately.

## Measured LOP3 image-classifier results (separate from the router proof)

The exact kernel audit passes. All 12 kernels compile without register spills or local memory traffic. Bit-exact vote and predicate checks pass at every tested tail size. The fused bridge matches the reference on all 65,536 enumerated low-bit patterns (one bit per nibble, with the other bits held at two constants); this is not exhaustive over all 64-bit inputs. Telemetry checks pass: peak memory stays under the cap on every run and device memory after process exit was 2 MiB in each of the six archived runs, below the 50 MiB gate (the in-process PyTorch allocation at exit was zero).

The pack-charged end-to-end speed gate fails. At batch 65536 the packed path runs at 0.86x the fp16 baseline (95% CI 0.863 to 0.866). At batch 262144 it runs at 0.86x (95% CI 0.862 to 0.869). The old-packer/new-packer speed ratio (pack_base / pack) is 0.96 at batch 65536 and 1.08 at 262144; both fail the 2x packer-speedup gate. At 262144, the new packer alone takes about 2089 us versus 267 us for the kernel, showing that packing dominates the measured path. Repacking on every call erases the kernel-level gain.

Two alternative packing strategies were measured as controls. The tiled variant reaches 1.01x over fp16 at batch 262144 when its packing cost is charged end to end, and 1.02x for the alternative cached-load kernel. The latter also repacks every call: the name `tiled_cached_e2e` describes the inference load variant, not persistence of the packed layout. The vector variant reaches 0.68x. No cached-layout-vs-repacked comparison was measured. These classifier timings are not accuracy-matched: on Fashion-MNIST the three-seed mean FP16 MLP accuracy is 87.94% versus 85.87% for wht3 (about 2.07 percentage points lower).

The training gate fails on one of two datasets. On fashion_mnist the wht3 arm beats the raw baseline on discretized accuracy (0.859 vs 0.857). On synthetic_boolean_mix it does not (0.403 vs 0.405). The primary gate compares wht3 to raw_tt on accuracy and discretization gap, and also requires zero cubics in even_a16. Separately, the paired wht3-minus-even_a16 accuracy difference is +0.55 pp on Fashion-MNIST and -0.63 pp on synthetic_boolean_mix, outside the 0.15 pp tolerance on both; this comparison is not part of the primary training pass predicate. The zero-cubic constraint for even_a16 holds on both.

## Reproduction and limits

From this directory, `sh check.sh` validates the shipped manifest, replays the CPU exact and router oracles in three interpreter modes and recomputes the decisions from the archived receipts. The archived timings, compiler audit, power readings and training results are not newly generated by that command.

To attempt a fresh GPU run on the specified SM 8.6 RTX 3080 environment with the Python dependencies, CUDA toolchain and Fashion-MNIST data available, use a new output directory (not the sealed receipts):

```sh
OUT=$(mktemp -d)
python3 -I -B run_seed.py 42 --out-dir "$OUT"
python3 -I -B run_seed.py 43 --out-dir "$OUT"
python3 -I -B run_seed.py 44 --out-dir "$OUT"
python3 -I -B run_seed.py vector --out-dir "$OUT"
python3 -I -B run_seed.py tiled --out-dir "$OUT"
python3 -I -B run_seed.py width40 --out-dir "$OUT"
python3 -I -B score.py "$OUT" --write
python3 -I -B score.py "$OUT"
```

The script checks downloaded Fashion-MNIST files against pinned hashes. The archived `receipts/original_failure.txt` contains only a Fashion-MNIST image-archive checksum failure diagnostic, not a passing benchmark receipt; no other conclusions about that failed run follow from the one line. The GPU commands above are provided from the shipped driver, not a new device replay.
