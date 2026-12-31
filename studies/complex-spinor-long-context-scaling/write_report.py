"""Render the evidence tables and study interpretation for the public bundle."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from visualize import load, T, ARMS, pooled
from crosscheck import independent


def read(file):
    return json.loads((ROOT/file).read_text())


def table(header, rows):
    def line(row):
        return '| ' + ' | '.join(str(v) for v in row) + ' |'
    return '\n'.join([line(header), line(['---']*len(header)), *map(line, rows)])


def select(records, t, a):
    return [r for r in records if int(r['T']) == t and r['arm'] == a]


def sump(records, key):
    return sum(int(x[key]) for x in records)


def write():
    independent()
    plan = read('PREREGISTRATION.json')
    verdict = read('VERDICTS.json')
    review = read('MUTATIONS.json')
    parity = read('R4.json')
    nv = read('NVML.json')
    numeric = read('CPU_REPLAY.json')
    tr, de, wi, ph, ne = map(load, ['TRAIN_SCALING', 'DECODE_SCALING', 'WIKITEXT_NLL',
                                    'EXTRAPOLATION', 'NEEDLE_RECALL'])

    def score(a, t, k):
        return verdict['paired'][a][str(t)][k]

    def series(a, field):
        return [score(a, t, field) for t in T]

    def avg(rows, k):
        return math.fsum(float(r[k]) for r in rows)/len(rows)

    def label(b):
        return 'PASS' if b else 'FAIL'

    verdicts = [
        'All four complex outputs below 1e-5 in relative infinity norm, no spills.',
        'C and H both cross on time and board efficiency at 2,048. Neither beats A on peak allocation.',
        'C and H have smaller caches throughout. A wins every latency pair against both at 8,192.',
        'C, R and H each win all 9 primary test NLL pairs vs A and all 3 at 8,192.',
        'H misses both 95% thresholds. At distance 4,000 it retrieved 26 of 384 answers.',
        'C beats R in 9/9 primary phase comparisons and 7/9 primary Wiki pairs. The gate requires both sweeps.'
    ]
    gates = table(['Gate', 'Result', 'Evidence'], [(name, label(val), s) for (name, val), s in
                  zip(verdict['gates'].items(), verdicts)])
    crosses = []
    for a, x in verdict['T_star'].items():
        crosses.append([a]+[x[k] or 'none' for k in ['train_ms_step', 'train_peak_mib',
            'train_energy_tok_per_j', 'train', 'decode_ms_tok', 'decode_cache_bytes',
            'decode_energy_tok_per_j', 'decode', 'test_nll', 'systems_wiki']])
    cross = table(['vs A', 'Time', 'MiB', 'Train tok/J', 'Train 3', 'Decode time', 'Bytes',
                   'Decode tok/J', 'Decode 3', 'NLL', 'All 7'], crosses)
    system_rows, nll_rows, gap_rows, phase_rows, needle_rows = [], [], [], [], []
    for t in T:
        nll_rows.append([t]+[f'{avg(select(wi, t, a), "test_nll"):.5f}' for a in ARMS]+
                        [f'{score(k, t, "test_nll")["mean"]:+.5f}' for k in ['C-A', 'R-A', 'H-A', 'C-R']])
        for pair in ['C-A', 'H-A', 'R-A', 'C-R']:
            test = score(pair, t, 'test_nll')
            gap_rows.append([t, pair]+[f'{v:+.5f}' for v in test['deltas']]+
                            [test['wins'], f'{test["p_one_sided"]:.3f}'])
        for a in ARMS:
            x, y = select(tr, t, a), select(de, t, a)
            system_rows.append([t, a, 8192//t, f'{avg(x, "ms_step"):.3f}', f'{avg(x, "peak_mib"):.2f}',
                f'{pooled(x, "energy_tok_per_j"):,.0f}', f'{pooled(y, "ms_tok"):.3f}',
                f'{int(y[0]["cache_bytes"]):,}', f'{pooled(y, "energy_tok_per_j"):.2f}'])
            p = select(ph, t, a)
            exact = [int(r['greedy_exact']) for r in p] if t < 8192 else []
            phase_rows.append([t, a, ' / '.join(map(str, exact)) or 'none',
                f'{sum(exact)}/768' if exact else 'none', f'{sump(p, "parallel_exact")}/768',
                f'{avg(p, "teacher_nll"):.5f}'])
            rows = select(ne, t, a)
            groups = [[r for r in rows if int(r['distance']) == d] for d in (64, t//2, t-96)]
            far = groups[-1]
            needle_rows.append([t, a]+[sump(g, 'exact') for g in groups]+
                [f'{100*sump(far, "exact")/384:.2f}%', sump(far, 'both_correct'), sump(far, 'changed_pred')])
    system_table = table(['T', 'Arm', 'B', 'Train ms/step', 'Peak MiB', 'Train tok/J', 'Decode ms/tok',
                          'Cache B', 'Decode tok/J'], system_rows)
    nll_table = table(['T', *ARMS, 'C-A', 'R-A', 'H-A', 'C-R'], nll_rows)
    gap_table = table(['T', 'Pair', '24017', '24043', '24089', 'Wins', 'p (lower)'], gap_rows)
    phase_table = table(['T', 'Arm', 'Cached by seed', 'Cached exact', 'Parallel exact', 'Teacher NLL'], phase_rows)
    needle_table = table(['T', 'Arm', '64', 'T/2', 'T-96', 'Far accuracy', 'Both right', 'Changed guess'], needle_rows)
    phase_contrast = []
    for t in T[:3]:
        for pair in ['C-A', 'R-A', 'H-A', 'C-R']:
            test = score(pair, t, 'greedy_exact')
            phase_contrast.append([t, pair, *test['deltas'], test['wins'], test['ties'],
                                   f'{test["p_one_sided"]:.3f}'])
    phase_pairs = table(['T', 'Pair', '24017', '24043', '24089', 'Wins', 'Ties', 'p (higher)'], phase_contrast)
    num_table = table(['T', 'Delays', 'Forward', 'dV', 'dW', 'Ring', 'Max abs scan-ring'],
        [[r['t'], ','.join(map(str, r['banks'])), *[f'{v["max_rel"]:.3e}' for v in r['errors'].values()],
          f'{r["parallel_ring_abs"]:.3e}'] for r in numeric if not r['real']])
    meter_rows = [[x['pass_name'], x['status'], f'{x["seconds"]:.2f}', x['samples'], x['distinct_mw'],
                   f'{x["max_gap_ms"]:.1f}', f'{x["mean_w"]:.2f}', f'{x["energy_wh"]:.4f}',
                   x['cleanup_bytes'], x['post_mib']] for x in nv]
    meter_table = table(['Worker', 'Status', 's', 'Polls', 'Distinct mW', 'Max gap ms', 'Mean W',
                         'Wh', 'Live B', 'Post MiB'], meter_rows)
    info = verdict['kernels']['complex']
    dmean = [avg(select(wi, t, 'C'), 'test_nll')-avg(select(wi, t, 'A'), 'test_nll') for t in T]
    totals = {a: sum(sump(select(ph, t, a), 'greedy_exact') for t in [4096]) for a in ARMS}
    diagnostic = [sump([r for r in select(ne, 4096, a) if r['distance'] == '4000'], 'exact') for a in ARMS]
    wins_ca = sum(score('C-A', t, 'test_nll')['wins'] for t in T)
    ms_c, ms_a = avg(select(tr, 8192, 'C'), 'ms_step'), avg(select(tr, 8192, 'A'), 'ms_step')
    tj_c, tj_a = pooled(select(tr, 8192, 'C'), 'energy_tok_per_j'), pooled(select(tr, 8192, 'A'), 'energy_tok_per_j')
    nll_c, nll_a = avg(select(wi, 8192, 'C'), 'test_nll'), avg(select(wi, 8192, 'A'), 'test_nll')
    cache_c, cache_a = int(select(de, 8192, 'C')[0]['cache_bytes']), int(select(de, 8192, 'A')[0]['cache_bytes'])
    peak_c, peak_a = avg(select(tr, 8192, 'C'), 'peak_mib'), avg(select(tr, 8192, 'A'), 'peak_mib')
    dec_c, dec_a = pooled(select(de, 8192, 'C'), 'ms_tok'), pooled(select(de, 8192, 'A'), 'ms_tok')
    ms_r, tj_r = avg(select(tr, 8192, 'R'), 'ms_step'), pooled(select(tr, 8192, 'R'), 'energy_tok_per_j')
    gap_8192 = score('C-A', 8192, 'test_nll')['mean']
    shipped_pin = hashlib.sha256((ROOT/'PREREGISTRATION.json').read_bytes()).hexdigest()
    text = f"""# Complex spinor long-context scaling on an RTX 3080 Laptop GPU

**No all-metric crossover through T = 8,192 bytes. Gates G1 and G4 pass; G2, G3, G5 and G6 fail.**

At T = 8,192 the complex spinor arm C trained at **{ms_c:.3f} vs {ms_a:.3f} ms/step** against Flash SDPA arm A ({ms_a/ms_c:.2f}x faster) and delivered **{tj_c:,.0f} vs {tj_a:,.0f} training tok/J** ({tj_c/tj_a:.2f}x) on board-level NVML energy.

Its WikiText-2 test NLL was **{nll_c:.5f} vs {nll_a:.5f} nats/byte**, a mean paired gap of {gap_8192:+.5f} with {wins_ca}/12 seed wins across T = 1024 to 8192. Its **{cache_c:,} B** cache was **{cache_a/cache_c:.0f}x smaller** than A's **{cache_a:,} B**.

The real diagonal arm R led raw training speed and energy at **{ms_r:.3f} ms/step** and **{tj_r:,.0f} tok/J**.

A kept the lead on peak training allocation (**{peak_a:.2f} vs {peak_c:.2f} MiB**) and eager B=1 pooled decode latency (**{dec_a:.3f} vs {dec_c:.3f} ms/byte**).

At T = 4,096 (32x mod-32 phase extrapolation) the complex phase separated cleanly from real decay: exact cached counts out of 768 were H {totals['H']}, C {totals['C']}, R {totals['R']} and A {totals['A']}.

All dense cores collapsed on distance-4,000 verbatim key-value retrieval (A {diagnostic[0]}, C {diagnostic[1]}, R {diagnostic[2]}, H {diagnostic[3]} out of 384), which motivates CUDA-Graphed batched decode, activation checkpointing and a separate deterministic external memory layer.

[Explore the curves by seed](SCALING.html) · [Preregistration](PREREGISTRATION.json) · [All decisions and paired differences](VERDICTS.json)

{gates}

## What crossed

Each entry is the **smallest measured T** with strict paired wins on **all three seeds there and at every larger T**. CH requires both C and H. Train 3 combines step time, memory and training efficiency. Decode 3 combines latency, cache capacity and decode efficiency.

A tie loses the gate. The grid gives no continuous crossing estimate. "None" means no qualifying suffix of the grid exists. The last column combines all six systems metrics and test NLL.

Requiring strict wins on phase and all three retrieval distances also has no qualifying H suffix on the primary grid.

{cross}

### Measured scaling

{system_table}

Time per step or token is total seconds divided by total work, converted to milliseconds. Efficiency is total tokens divided by total joules. Peak MiB is the seed mean of per-run peak live CUDA allocations.

These aggregates aid comparison. Decisions use the underlying seed pairs, without rounding. [Training](TRAIN_SCALING.csv) and [decode](DECODE_SCALING.csv) include duration, tokens, samples, joules, average W, J/token, tok/J and Wh per timed run.

- **R was the fastest training arm at every T on the three-seed mean.** The complex mixer incurs extra FP32 operations and saved tensors. No operator timing breakdown was collected.

- **No OOM at any tested length.** Allocated training memory stayed nearly flat under fixed tokens per update. All arms also hold resident evaluation windows whose size grows with T. Peak allocation excludes CUDA context and allocator reserve.

- **Decode is batch one with host dispatch.** A reads an increasingly large KV prefix, yet wins at 8,192 against C and H on all latency pairs. This applies to these eager implementations and does not establish a hardware limit.

- Cached and full first-token argmax agreed in {sump(de, 'same_top1')}/48 cases. Maximum absolute first-logit difference was {max(float(x['first_max_abs']) for x in de):g}. The final timed repetition matched the warm-up byte stream in every cell. No claim of bitwise identity between parallel and incremental execution is made.

## WikiText-2 final next-byte test loss

{nll_table}

C's average gap versus A widened across this grid from {dmean[0]:+.5f} to {dmean[-1]:+.5f} nats/byte. Each point fits a fresh model on a new random window sample with fixed training tokens.

The curve mixes changes in T, batch size, sampled text and optimization. It cannot isolate the benefit of extending a fixed checkpoint's context. These are 64 sampled windows per seed, with possible overlap. The test set was never used to select a checkpoint.

### Paired NLL differences

Differences are first arm minus second arm. Lower is favorable. Seeds, in the displayed order, are the units of comparison. Each p is the descriptive exact one-sided sign-test tail after dropping ties. Even 3/3 wins give p = 0.125. Lengths share seeds and synthetic prefixes, so pooling them into an independent-sample significance test would be misleading. No multiplicity-adjusted discovery is claimed.

{gap_table}

C wins {sum(s['wins'] for s in series('C-R', 'test_nll'))}/12 Wiki pairs vs R, including {sum(s['wins'] for s in series('C-R', 'test_nll')[:3])}/9 at the primary lengths. At 2,048 the sign changes. G6 is a failure to establish uniform superiority. It does not prove equivalence or absence of a phase effect. [Validation and test means](WIKITEXT_NLL.csv) use nats per byte.

## Phase composition and associative retrieval

These two tasks **share one set of trained weights** per arm and seed. WikiText uses a separate fit. No arm was jointly trained on all three tasks. Every synthetic update used 32 phase rows and 32 associative rows of length 128. The objective sums two mean cross-entropies, one on all phase successors and one on eight query answers per associative row. There were 512 updates per arm and seed.

### Eight odd mod-32 increments

We enumerate every initial phase 0 through 31 with each odd increment 1 through 15. The model sees the first two symbols, then predicts x2 through xT by feeding back its own argmax. One error loses the trajectory. The parallel diagnostic supplies the true preceding tokens and counts sequences without a wrong prediction after the ambiguous first target. Parallel 8,192 is an extension only.

{phase_table}

C beat R on exact cached trajectories in **9/9** primary pairs. At 4,096 the three per-seed gains were 183, 213 and 128 sequences out of 256. R fell from 394 to 128 pooled exact sequences across the primary grid. H led the pooled phase scores but had lower counts than C on seed 24089. A failed every complete continuation, even though many individual teacher-forced predictions were correct.

The gate needs at least 244/256 at **every** primary endpoint and seed. [Exact and teacher-forced counts](EXTRAPOLATION.csv) include per-seed errors. The grid tests longer sequences of familiar periods, with no held-out frequency.

{phase_pairs}

### One-byte associative needle, seven distractors

{needle_table}

Each distance column gives **correct out of 384**. Far distances are 928, 1,952, 4,000 and 8,096 respectively. At each distance and seed, 64 base prompts have a paired variant changing just the queried value. The last two columns count pairs out of **192** at the far distance for which both variants were right or the prediction changed. A model ignoring the changed byte cannot get both variants right.

At distance 4,000, H beat C on all three seeds with **9 vs 6, 8 vs 1, and 9 vs 2** correct out of 128. Yet H solved both variants just **once in 192 pairs**. C never changed its predicted byte in any of the 768 far pairs across the four lengths. No arm reached the 122/128 per-seed gate even at distance 64.

Training uses independent uniform filler bytes 128-255, eight distinct keys from 32-47 and independent values from 64-127 in random disjoint slots. The last eight positions contain all query keys in shuffled order.

The distance d counts from the stored value to the final query key. Scoring takes the exact argmax over all 256 output bytes. Guessing uniformly over the value alphabet gives 1/64, or six expected successes in 384 trials.

The task tests a single verbatim value byte with a structured alphabet. It combines a changed query layout with length extrapolation far beyond the 128-byte training context. Any low score can reflect inadequate learning of the lookup rule, the changed layout, length, or a bottleneck in the mixer. This cannot by itself prove an intrinsic fixed-state ceiling. See [every distance and seed](NEEDLE_RECALL.csv).

## Kernel replay and numerical limits

{num_table}

Each relative error is the largest over channels of max absolute error over time divided by that channel's max absolute FP64 reference over time, denominator floor 1e-30. This is the preregistered relative infinity norm. The final column gives an absolute GPU-to-GPU difference, which can exceed 1e-5. The threshold applies to the four FP64-relative columns. The maximum across these is {max(verdict['complex_max_rel'].values()):.6g}.

The audit regenerates input, coefficients and cotangents without GPU dependencies. It solves the CPU recurrence sequentially using FP64 two-by-two real matrices, reverse propagation by the transpose of the next coefficient, and analytic coefficient derivatives.

An independent FIFO checks the ring. Four complex pairs cover both delay banks, including one near-unit rotating chain. [CPU replay](CPU_REPLAY.json) includes lane errors for all 16 cases including real controls.

The {info['count']} distinct observed complex kernel specializations used at most {info['max_registers']} registers, {info['max_shared']} shared bytes and {info['max_spills']} spills per compiled metadata. G1 includes the model specializations. One launch per bank and direction excludes projections, coefficient construction, gating, layout transforms, cache handling and the MLP.

## Study design and limits

**2,240,256 parameters per arm**, including biases. The width is 256, with four pre-layer-normalized residual blocks, 256 to 768 QKV, 256 to 256 output, 256 to 512 to 256 SiLU MLP, final layer norm and untied 256-byte embedding and output. Seeds are 24017, 24043 and 24089. Order rotates by seed and length. T is measured in byte tokens.

| Arm | Mixer and cache |
| --- | --- |
| A | Four causal Flash SDPA blocks, four heads of width 64 each, base-10,000 RoPE, full BF16 KV. |
| C | Complex pairs with magnitude 0.999 sigmoid(1 + k_even), angle pi tanh(k_odd) and SiLU(q) gating. Delay pairs (1,2), (4,8), (16,32), (1,1) by block. FP32 circular states. |
| R | Same delays and gating, independent real coefficients 0.999 sigmoid(1 + k). |
| H | C with block two replaced by one Flash SDPA layer. Three RoPE heads attend causally within aligned 256-byte blocks. One unrotated content head attends globally and causally. |

For C and R the packed state capacity is 4 x 256 x (2 + 8 + 32 + 1) bytes at batch one. A reserves 4 x 2 x 2 x 256 x (T + 31) bytes. H reserves 35,840 recurrent bytes plus 196,608 local KV bytes and 256 x (T + 31) global bytes. Counts exclude the static model, RoPE tables and benchmark reset snapshots.

Torch 2.15.0 and Triton 3.9.0 ran eagerly on {plan['device']}, compute capability 8.6. BF16 autocast projections and Flash-only SDPA, FP32 parameters, scan, rotation arithmetic, loss and optimizer. TF32 disabled. Fused AdamW used learning rate 0.002, betas 0.9 and 0.999, epsilon 1e-8, decay 0.01 and global gradient norm clip 1. Six disposable warm-up updates preceded fresh initialization.

WikiText-2 raw v1 used pinned local parquet splits with offline mode. Nonblank original rows were joined by a newline and UTF-8 encoded. Python Random(1000 x seed + T) sampled T+1 byte windows with replacement from the corresponding split.

The earlier study's loader convention and 128 updates are retained. The 8,192 tokens per update give 1,048,576 training targets per fit. Validation used 32 windows.

Unlike the earlier study, the width, training tokens, seeds and hybrid topology changed. Cross-study differences cannot be attributed solely to longer context.

**Training** includes dispatch, forward, backward, clipping and optimizer. **Decode** primes T-1 bytes of the first test row outside timing. It then inputs the last prompt byte and feeds argmax back over 32 steps at contexts T through T+31. One warm-up block precedes synchronized repetitions totaling at least one active second.

## Board power, cleanup and run history

{meter_table}

Real pynvml samples measured whole-board power on GPU 0. Integration uses trapezoids over monotonic nanoseconds and milliwatts with synchronized endpoints. The worker totals cover the trace including evaluation, compilation and gaps. Their sum is {sum(r['energy_wh'] for r in nv):.4f} Wh including the failed attempt. The performance CSVs use only the measured intervals.

**No idle baseline was subtracted.** The `nvml_avg_power_w` column and every tok/J figure are **board-level NVML values, not GPU-only**: they include background board draw and exclude CPU, display-system and wall-supply costs outside the GPU board.

The roughly 5 ms poll cadence produced many repeated values. The few distinct readings and occasional sampling gaps make short decode estimates sensitive to sensor averaging and preceding work.

Small energy differences deserve caution. Each seed provides one timed training interval and one set of repeated decode blocks, without independent timing replications.

The plan and its checksum predate the first admitted GPU worker. The plan SHA-256 recorded at registration was **{verdict['plan_sha256']}**. Every worker checked it.

One initial guard refusal launched no GPU work. A 1,024 worker then failed at final corpus hashing after measurements; all 12 cells of that worker were rerun together and the incomplete pass contributes no benchmark rows.

Some attention test losses varied on rerun despite paired initialization. Results are observations from the complete runs and do not imply bitwise reproducible GPU training.

[Worker summaries](NVML.json) record start and end times, power sample counts and post-exit memory. Workers ran serially, all CUDA cleanup readings were zero and all post-exit readings were 2 MiB. Raw worker logs and power traces are not part of this public bundle.

## Reproduction and audit

The portable verifier needs Python and NumPy. It re-derives every gate, paired sign test and crossover length from the five shipped CSVs, recomputes the CPU reference recurrence with its independent FIFO ring check for all 16 numerical cases, and checks the meter arithmetic, cache formulas, corpus windows, environment record and preregistration pin. It does not retrain weights or remeasure board power.

```bash
export CUDA_VISIBLE_DEVICES=""
sha256sum -c SHA256SUMS
python3 -I -B verify_audit.py
python3 -I -B run_r4.py
python3 -I -B mutations.py
python3 -I -B crosscheck.py
python3 -I -B reduce_results.py
python3 -I -B visualize.py
python3 -I -B write_report.py
```

The three isolated audits used -I -B, -I -O -B and -I -B -W error. Each returned the identical {parity['runs'][0]['bytes']}-byte stdout with SHA-256 `{parity['runs'][0]['sha256']}`.

**{review['killed']} mutations killed, {len(review['survivors'])} survivors.** [Negative controls](MUTATIONS.json) cover numerical sign, missing conjugation, ring indexing, telemetry, every CSV row, verdicts, registration and source syntax.

[R4 receipts](R4.json) and raw stdout are included. crosscheck.py recomputes G2-G6 and all reported crossover lengths from the five CSVs alone.

## Public release notes

The shipped PREREGISTRATION.json is a scrubbed copy of the registered plan. Two internal campaign identifiers were replaced with public names. No metric, seed, length, gate, threshold or design value changed.

The original file hashed to **{verdict['plan_sha256']}**; the shipped file pins to **{shipped_pin}**. ENVIRONMENT.json and VERDICTS.json record the original hash, and verify_audit.py checks both pins.

This bundle ships the five primary CSVs and the sealed JSON summaries, not the raw worker logs, power traces or device scan arrays. Device-side residuals in CPU_REPLAY.json are checked for structure and internal consistency and cannot be recomputed without the excluded scan arrays.

The original closed-bundle mutation suite killed 560 of 560 controls; the public self-contained suite above kills {review['killed']} of {review['total']}. SHA256SUMS seals every file in this directory.
"""
    (ROOT/'REPORT.md').write_text(text)


if __name__ == '__main__':
    write()
