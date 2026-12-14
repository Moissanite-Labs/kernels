# Exact routing, elastic backpressure and speculative sampling

All four cells fire for 4,096 ticks. A proposal whose acceptance
probability is strictly below one passes every draw after rounding.
How much can we infer from either observation? The three kernels below
keep the integer counts behind each decision and replay them against
an independent rational calculation.

| Decision | Exact result | Derivation |
|---|---|---|
| Which four IDs should survive? | The tree gains 3/16 on prefix edits. The circle gains 3/32 on angular motion. The mixed gate beats both from three observations and clears both corrected tests under both nulls at seven and eight. | [Geometry and permutations](ROUTING.md) |
| Can all four cells keep firing? | A full-rate prefix hides a limiting rate of 4100/4101. One extra credit restores peak rate. An empty wait circuit needs five extra slots for peak rate even though one unlocks it. | [FIFO traces and cycle certificates](ELASTIC.md) |
| Should this proposal survive? | In each precision 32 wider ratios round to one. Keeping the original ticket counts gives zero decision errors and recovers the exact target histogram. | [Rounding and residual mass](SAMPLING.md) |

## Replay

Run from the repository root with a C11 compiler supporting the two
sanitizers, Python 3.10 or later and a POSIX shell.

```sh
sh studies/exact-berkovich-systolic-boundary/check.sh
```

The script uses GCC, the Python standard library and a temporary build
directory. Three isolated runs (`-I -B`, `-I -O -B`, `-I -B -W error`)
must each reproduce [replay.txt](replay.txt). The `-O3` and
`-O1 -g -fsanitize=address,undefined` builds independently reproduce
the same bytes. All C builds use `-std=c11 -pedantic -Wall -Wextra -Werror`.
The oracle uses integers and fractions, including for the rounding controls.

Timing goes to standard error. Each build must reach at least one
million checks per CPU second on one thread for **both** the four-cell
cycle-ratio solve and the four-token sampling decision with a prebuilt
alias table. The deterministic output includes oracle-checked checksums
for 1,000,000 solves and 8,388,608 decisions. There is no timing gate on
the geometry experiment. All three studies use synthetic inputs and make
no end-to-end training, generation, hardware or detector performance claim.
