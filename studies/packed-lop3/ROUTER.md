# What a failed guess costs

A decoder can draft three tokens and then check them together. In this model one check costs one plain decoding step and each guess costs a quarter step. The check emits the accepted tokens plus one more. If all three guesses fail, one token costs 7/4 steps. An average over many steps can hide that first loss.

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

For each of those 14 settings, every tested length has a violating path from deficit zero. None does from the first cooldown step. At D = 12 and R = 8 the largest excess through length 200 is 119/36 plain steps. The original journal replay only counts threshold crossings with immediate re-entry. It cannot estimate wall time for probes or cooldown.

## When a margin certificate works

Suppose the gap between two scores is positive and changes by exactly `gᵀδ`. For a symmetric positive definite matrix H, Cauchy-Schwarz applied to `H^(-1/2)g` and `H^(1/2)δ` bounds the squared change by `(gᵀH⁻¹g)(δᵀHδ)`. Require a strict inequality against the squared gap.

At equality a perturbation proportional to `-H⁻¹g` can force a tie. For a nonlinear score, a local gradient needs a separate bound on the remainder.

The oracle rejects singular and indefinite matrices. With H = diag(1,0), g = (0,1) and δ = (0,-3), a pseudoinverse gives zero while a gap of two reverses. Even H = I can fail in binary64. Squaring 1e-170 underflows to zero, so a change of about -1e-20 can pass a naive check at margin 1e-21. The test uses exact fractions for the decision and reproduces the floating-point error separately.

## Measured results

The exact kernel audit passes. All 12 kernels compile without register spills or local memory traffic. Bit-exact vote and predicate checks pass at every tested tail size. The fused bridge matches the reference on all 65536 input pairs. Telemetry checks pass: peak memory stays under the cap on every run and post-exit memory returns to zero.

The pack-charged end-to-end speed gate fails. At batch 65536 the packed path runs at 0.86x the fp16 baseline (95% CI 0.863 to 0.866). At batch 262144 it runs at 0.86x (95% CI 0.862 to 0.869). The packer ratio at batch 262144 is 1.08, meaning the packing step costs more than the kernel it feeds. Repacking on every call erases the kernel-level gain.

Two alternative packing strategies were measured as controls. The tiled variant reaches 1.01x over fp16 at batch 262144 when its packing cost is charged end to end, and 1.02x when the packed layout is cached across calls. The vector variant reaches 0.68x. Both still pay packing on every call in the main path.

The training gate fails on one of two datasets. On fashion_mnist the wht3 arm beats the raw baseline on discretized accuracy (0.859 vs 0.857). On synthetic_boolean_mix it does not (0.403 vs 0.405). The paired difference swings from +0.55 pp to -0.63 pp across datasets, outside the 0.15 pp tolerance. The zero-cubic constraint holds on both.
