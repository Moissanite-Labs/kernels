# Online DAWG tree speculative decode with batched LUT4 projections on RTX 3080

This study tests whether a suffix automaton (DAWG) built over the prompt and generated history can propose multi-token draft trees that a 4-bit LUT4 language model verifies in one batched forward pass. The target is a 4B parameter model with 4-bit LUT4 weight compression running on an RTX 3080 Laptop GPU (8 GiB, sm_86).

Three tree widths (K=8, 12, 16) are compared against greedy base decoding and two linear prompt-lookup baselines (PLD4, PLD8) across 24 prompts in four families: code, structured/math, RAG and cold prose.

The result is a partial domain win. DAWG-8 is fastest overall at 41.66 tok/s, reaching 1.180x base, 1.101x PLD8 and 1.032x PLD4. It wins on code and structured/math, trails on RAG, and adds 3.49% latency on cold prose against a preregistered 1% ceiling. The cold-prose gate failed on both runs, so tree speculation stays off by default. Code is the strongest case: DAWG-8 beat base and PLD8 on all six prompts.

## Correctness

Both complete 24 x 6 runs produced bit-exact greedy parity. Each arm generated 7,059 token IDs including any terminating EOS, for 84,708 IDs across the two runs. The 240 generations from the five non-base arms had 0/70,590 token differences against their paired base, including lengths. All final cache digests matched.

An independent replay found identical sequences, proposals, selected paths and target predictions between the two runs. This establishes greedy token and final-state parity on this suite. It does not measure answer quality or establish equality of every logit.

## Headline results (optimized follow-up pass)

Rates divide pooled token counts by summed synchronized decode time. Energy figures come from NVML board power samples, not wall power.

| Family | Arm | tok/s | x Base | x PLD8 | J/tok | tok/J | Res MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | Base | 35.39 | 1.000 | 0.567 | 2.186 | 0.458 | 3134 |
| code | Linear_PLD4 | 59.33 | 1.677 | 0.950 | 1.228 | 0.814 | 3332 |
| code | Linear_PLD8 | 62.44 | 1.765 | 1.000 | 1.140 | 0.877 | 3548 |
| code | DAWG_8 | 75.45 | 2.132 | 1.208 | 0.958 | 1.044 | 3484 |
| code | DAWG_12 | 65.12 | 1.840 | 1.043 | 1.152 | 0.868 | 3682 |
| code | DAWG_16 | 49.63 | 1.403 | 0.795 | 1.533 | 0.652 | 3842 |
| RAG | Base | 35.10 | 1.000 | 1.009 | 2.191 | 0.456 | 3170 |
| RAG | Linear_PLD4 | 35.17 | 1.002 | 1.011 | 2.172 | 0.460 | 3352 |
| RAG | Linear_PLD8 | 34.79 | 0.991 | 1.000 | 2.199 | 0.455 | 3586 |
| RAG | DAWG_8 | 33.73 | 0.961 | 0.969 | 2.289 | 0.437 | 3522 |
| structured/math | Base | 35.20 | 1.000 | 1.136 | 2.203 | 0.454 | 3174 |
| structured/math | Linear_PLD4 | 39.09 | 1.111 | 1.262 | 1.935 | 0.517 | 3352 |
| structured/math | Linear_PLD8 | 30.98 | 0.880 | 1.000 | 2.436 | 0.411 | 3570 |
| structured/math | DAWG_8 | 41.76 | 1.187 | 1.348 | 1.828 | 0.547 | 3524 |
| cold_prose | Base | 35.73 | 1.000 | 1.004 | 2.136 | 0.468 | 3096 |
| cold_prose | Linear_PLD4 | 35.64 | 0.998 | 1.001 | 2.081 | 0.481 | 3274 |
| cold_prose | Linear_PLD8 | 35.60 | 0.996 | 1.000 | 2.073 | 0.482 | 3492 |
| cold_prose | DAWG_8 | 34.52 | 0.966 | 0.970 | 2.180 | 0.459 | 3446 |
| overall | Base | 35.30 | 1.000 | 0.933 | 2.184 | 0.458 | 3174 |
| overall | Linear_PLD4 | 40.36 | 1.143 | 1.067 | 1.862 | 0.537 | 3352 |
| overall | Linear_PLD8 | 37.83 | 1.072 | 1.000 | 1.980 | 0.505 | 3586 |
| overall | DAWG_8 | 41.66 | 1.180 | 1.101 | 1.822 | 0.549 | 3524 |
| overall | DAWG_12 | 37.95 | 1.075 | 1.003 | 2.023 | 0.494 | 3718 |
| overall | DAWG_16 | 32.43 | 0.919 | 0.857 | 2.376 | 0.421 | 3882 |

## What the numbers show

Code is the clear win. DAWG-8 reached 75.45 tok/s, which is 2.132x base and 1.208x PLD8. It used 0.958 J/tok against base at 2.186 J/tok. Long repeated spans in code give the suffix automaton many long matches, so the tree rarely needs to fork. DAWG-8 forked on just 2 of 223 code blocks.

Structured/math also wins. DAWG-8 reached 41.76 tok/s, which is 1.187x base and 1.348x PLD8, at 1.828 J/tok. The tree forked 128 times across six prompts, and those forks paid off because the target accepted branches often enough to beat both linear baselines on four of six prompts.

RAG and cold prose do not win. On RAG, DAWG-8 managed 33.73 tok/s against base at 35.10. The index rarely finds matches in retrieved passages, so most steps fall back to scalar decoding and pay the tree overhead without receiving any benefit.

On cold prose, DAWG-8 took 34.52 tok/s against base at 35.73, which is 3.49% more latency. The preregistered gate required each tree arm's pooled cold decode time divided by base to be strictly below 1.01. Both complete runs exited nonzero on this check.

## Why the cold-prose gate failed

All tree widths verified 25 blocks for just 14 accepted draft advances across 1,179 live cold-prose tokens. The generated continuations contained more repeated suffixes than the preparation replay predicted, but not enough to offset the cost of building and verifying trees that mostly miss.

The optimized K=8 block intervals averaged 88.65 ms. Each block emitted an average of 1.56 IDs, worth about 44 ms at the measured base rate. Even after the runtime optimization, that trade was unfavorable. The next unlock is a zero-match scalar bypass that skips tree construction entirely when the automaton finds no suffix match above the minimum length.

## What changed between the two passes

The initial runtime already captured fixed-width CUDA graphs and reused decoded weights across K inputs in the packed LUT4 kernel. PLD4 led the first pass at 40.33 tok/s overall. DAWG-8 took 4,235 steps against PLD8's 4,894, yet took 193.82 s against 186.16 s. The cost of verifying those steps erased the advantage.

The optimized runtime gathers the four convolution taps from each node's own path and batches the convolution, gates and pointwise normalization work. It keeps the shape of order-sensitive reductions, uses the release's one-token Triton recurrence on each parent state and writes results directly to the branch snapshots. One pinned copy stages the proposal. The CPU still reads predictions to decide the next branch.

The packed CUDA kernel, graph widths, mask, search, commit policy and weights stayed fixed. Six full and padded GDP probes at K=8/12/16 compared output, convolution and recurrent tensors bytewise with zero differences.

On the matched profiled step, uninstrumented K=8/12/16 wall time dropped by 25.2%, 28.9% and 28.7%. At K=16 the GDP interval fell from 79.43 to 20.08 ms. The LUT4 interval rose from 68.30 to 73.25 ms. This is a runtime speedup with no evidence of a faster LUT4 kernel. Host residual was under 0.3 ms throughout.

## Why K=8 worked best

DAWG-8 improved from 36.42 to 41.66 tok/s overall between the two passes and used 1.822 J/tok in the follow-up, versus 2.184 for base and 1.980 for PLD8. Extending K=12 to K=16 saved only four calls across the suite, left 32% of graph lanes unused and added 31.67 s of optimized decode time. DAWG-12's pooled margin over PLD8 was just 0.34%.

The sweet spot is K=8 because the verification cost scales with width while the acceptance rate does not improve enough to compensate.

## Energy measurement

Power figures come from NVML board-level samples at a target 5 ms period. The independent verifier clips and interpolates both endpoints of each trapezoid, sums joules and divides by time or tokens. There were 248,064 initial and 226,907 follow-up in-window samples.

The lowest per-run cadence was 199.995 Hz after rounding, and the largest gap was 25.34 ms, within the 160 Hz and 200 ms gates. These are GPU board power numbers, not wall power. They exclude CPU and system RAM energy. The laptop reported an 80 W cap and was otherwise uncontrolled, so small margins can reflect power, thermals, host contention and position in the rotation.

## Experimental scope

Hardware was GPU 0, an NVIDIA GeForce RTX 3080 Laptop GPU with 8 GiB, sm_86. One paired rotation per prompt per pass gives point estimates. Every generation uses the same prompt snapshot within its block, batch one, four loops, greedy first maximum, EOS 2 or 11 and a 512-ID cap.

Trees use the prompt and emitted history, minimum suffix three, depth eight and at most three children. PLD uses the prompt alone. The comparison changes indexing as well as branching, so it cannot attribute the entire gain to branching alone.

Synchronized wall time includes index construction, lookup, proposal staging, target verification, acceptance, commits, updates and per-step logging. It excludes prefill, capture, warm-up, telemetry startup, hashing and teardown. At the end of each arm the release hashes the concatenated bytes of all 56 convolution, 56 recurrent, 15 K and 15 V tensors in fixed order. The offline verifier compares those digests.

The 24 tasks use five CPython edits and one PyTorch CUDA edit, six two-excerpt technical questions, six executable JSON Lines traces and six original low-overlap writing prompts. Each sourced task carries repository links. Licenses are in `bench/`.

## Verification

An independent verifier reconstructed the prompt IDs, proposals, parent choices and walk from the observed prefix using a separate suffix scan. It checked 59,436 per-step records, termination, rotations, final cache digests, telemetry and cross-pass predictions. The CSV and Markdown headline values are checked against the recomputed metrics.

A mutation suite killed 147/147 mutants, including 15 executable integration and pooling formula changes tested against analytic controls. The rest alter copies of evidence, trace fields, cleanup, calibration, profiling or manifest entries. A separate preparation suite killed 134/134 algorithm mutations.

Three-mode receipts cover both verifiers and both mutation programs under `-I -B`, `-I -O -B` and `-I -B -W error`. All 12 checks returned 0 with empty stderr and identical stdout hashes per program. The AST scan found zero bare assertions across 19 Python files.

Post-run teardown showed 2 MiB before and after each complete run and diagnostic, no remaining compute PID, and zero PyTorch allocated and reserved bytes.

## Reproduction

The CPU-only verification runs the DAWG automaton tests, draft tree construction, rollout verification, replay against recorded traces, CPU tile and hybrid checks, a dry-run of the benchmark plan, and the CUDA kernel compile check. It needs the release tokenizer and configuration files plus a CPU-only PyTorch wheel.

```bash
export CUDA_VISIBLE_DEVICES=""
python3 -I -B verify_dawg_prep.py
```

The full GPU reproduction requires the original release environment, the model checkpoint and the host resource guard. See `PREREGISTRATION_GPU.json` for the sealed plan and `RUNS_GPU.json` for the run index. The GPU verifier and mutation suite are in `verify_gpu_bench.py` and `mutate_gpu_bench.py`.

## Files

| Path | Purpose |
| --- | --- |
| `src/dawg_tree.py` | online suffix automaton and tree drafting |
| `src/tree_runtime.py` | fixed-address tree replay for the per-loop cache |
| `src/tree_lut4_gemm.cu` | batched LUT4 projection kernel |
| `src/fast_tree.py` | optimized tree runtime with batched convolution and gates |
| `src/run_gpu_bench.py` | sealed benchmark harness |
| `src/live_gpu.py`, `src/post_gpu.py`, `src/profile_gpu.py` | launch, follow-up and profiling drivers |
| `bench/` | workload corpus, builder and licenses |
| `receipts/` | CPU preparation receipts |
| `receipts_gpu/` | GPU measurement receipts, tables and metrics |
| `verify_dawg_prep.py`, `mutate_dawg_prep.py` | CPU verification and mutation suite |
| `verify_gpu_bench.py`, `mutate_gpu_bench.py` | GPU evidence audit and mutation suite |
| `collect_gpu_bench.py` | table generation from raw evidence |
| `run_r4.py`, `run_r4_gpu.py` | three-mode parity checks |
| `PREREGISTRATION_GPU.json` | sealed experimental plan |
| `RUNS_GPU.json` | run directory index |
| `R4_PARITY.json`, `R4_PARITY_GPU.json` | three-mode parity receipts |
| `GPU_TEARDOWN.json` | post-run cleanup receipts |
