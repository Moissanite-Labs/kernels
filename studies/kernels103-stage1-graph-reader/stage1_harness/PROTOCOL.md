# Stage 1 run card and predeclared decisions

Use the files in this directory as one release. The ordinary byte model is the reference. The primary comparison crosses span features off/on with clause attention off/on. The historical checkpoint replay is separate. No weight files ship or persist. No downloading, compiler or Python NVML package is required.

## CPU verification

From this directory, the following checks use the standard library. The last command also runs the isolated CPU neural smoke check under the local PyTorch interpreter. Set `TORCH_PYTHON` to its absolute path on another host.

```sh
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0 HF_HUB_OFFLINE=1
sha256sum --check --strict --quiet SHA256SUMS
python3 -I -B verify_stage1_harness.py tokenizer hygiene ledger stimuli factorial parity promotion evidence
python3 -I -B diagnostic_replay.py | diff -u fixtures/replay102.json -
python3 -I -B benchmark_gen.py | diff -u fixtures/splits.json -
python3 -I -B run_r4.py | diff -u R4_PARITY.json -
```

For just the neural smoke run, use `"$TORCH_PYTHON" -I -B run_gpu_stage1.py --smoke-cpu`. A smoke pass means the software ran. No pilot accuracy, device, power or timing claim follows.

## Exclusive accelerator run

Only the next worker should run this block, after the owner releases the board. It expects a single RTX 3080, PyTorch with Flash SDPA, and the NVIDIA driver library. Pick a new output directory for each attempt. The program refuses an existing directory. The optional counter must report **cumulative whole-system microjoules** as one increasing integer with adequate time resolution and no wraps. CPU package energy alone is unsuitable.

```bash
set -euo pipefail
sha256sum --check --strict --quiet SHA256SUMS
export WEIGHTS=0 HF_HUB_OFFLINE=1
args=()
if [[ -n "${SYSTEM_ENERGY_UJ_FILE:-}" ]]; then
  args+=(--system-uj "$SYSTEM_ENERGY_UJ_FILE")
fi
CUDA_VISIBLE_DEVICES=0 "$TORCH_PYTHON" -I -B -u run_gpu_stage1.py \
  --gpu --out "../stage1-$(date -u +%Y%m%dT%H%M%SZ)" "${args[@]}"
```

Without a system counter the board experiment still runs. System energy is null and promotion fails. A failed NVML call, unrecognised device, non-finite tensor, changed split, replay discrepancy or nonzero allocator teardown aborts the run. Keep partial records. Only a final `results.json` plus `teardown.json` and successful exit constitute a complete run.

## Trial allocation

- Use seeds 24017, 24043 and 24089. Fit from scratch in RAM. Each seed uses the same 384 ordered blocks of 32 training clauses for every configuration. Use AdamW, learning rate 0.003, weight decay 0.01, gradient norm clip 1, no checkpoint choice and no test-time threshold fit. Match labelled blocks, optimiser updates, width 64 and readout. Measure extra attention work separately.
- Each block contains the generated training facts, six sampled filler clauses, a tail where applicable, one question and additional clauses sampled from the original training partition. Every deployed case keeps all background text. Feedback training uses teacher forcing on prior training actions only. Test feedback always reads the reader's own earlier decisions.
- Freeze the hashes in `fixtures/splits.json`. Score 120 historical and 216 fresh cases per seed, ordered identically across arms. The 24 historical streams per seed each have five branches. Each fresh length has eight chains, two per hop count, and nine branches. Names are disjoint between development and test. Frames, names and branches recur within a bank. Cases sharing a chain are paired observations.
- Fresh inputs contain exactly 4,096, 8,192 or 16,384 ASCII bytes. Each historical input contains 16,384 original subword tokens. All new arms retokenise the original text as bytes. Historical pins hash the full newline-joined input. Report native token totals and byte throughput separately.
- Run order is 0, 1, 2, 3a, 3b, A, B and the auxiliary whole-word pooling control. The graph arms each have 124,618 parameters. B has 136,903 with its parallel spelling decoder. B returns an answer from recurrence alone and has no ledger intervention or edit score. It retains the same training supervision plus a terminal answer target. Its empty answer can be scored as a string match only.
- The shared tagger scores background, source, destination and three relation classes. Its six inputs are five neighbouring word vectors and the clause context. A query needs one source and one to four relation tags in reverse text order. A write or retraction needs two entity candidates and one relation. The relative role scores choose their order. No text lookup supplies a class.
- The neural output is one of four actions plus operands. A malformed proposal cannot change the table. Keep the independently chosen action for diagnostics. The priority is the minimum top-two tag margin on selected words scaled by one million, truncated and capped at the maximum unsigned 32-bit integer. Reject an incoming weaker new key at capacity. Otherwise replace the least confident, oldest key. Retractions use key semantics. A correct live deletion additionally requires the exact old value and exact operands.

## Interpretation and stopping

`actual_locked` uses the reader's own frozen output stream. `arm0_locked_binding` holds Arm 0 actions and priorities fixed while substituting another arm's actual operands and query. Every annotated cell is `ORACLE_CEILING_ONLY`. All interventions on 3b keep its original trajectory of proposed operands. Only the unmodified path measures online performance. A different feedback trajectory would require new inference.

Count exact ordered triples on all clauses with operands, including rejected propositions. Count gate accuracy on correctly bound required writes as `gate_given_bound / bound`, unconditional exact writes as `write_ok / required`, and accepted write precision as `write_ok / writes`. Report undefined denominators as missing. For corrections and deletions require a matching live old value. Score query parsing before the first wrong link. Count rejoining paths separately through strict chain credit. An empty answer on a deletion requires a successful live edit even under the historical rule.

An experimental arm can advance only if **every seed and every bank-length group** passes all applicable criteria in `run_gpu_stage1.py` and `diagnostic_replay.py`.

| Quantity | Required |
|---|---|
| Correct answers and strict intact chains | Both strictly above Arm 0 |
| Exact write recall, live corrections per attempt, live deletions per attempt | Each at least 80% |
| False updates explicitly rejected | At least 90% |
| Non-facts predicted WRITE or RETRACT, current facts predicted RETRACT | At most 3% on each denominator |
| Ambiguous cases correctly abstained on fresh bank | At least 80% |
| 3b strict delayed-reference hits on fresh bank | Strictly above 3a |
| Summed serving time, peak allocated GPU memory | At most 110% of Arm 0, at most 1 GiB |
| Board and whole-system joules per correct answer | Both measured and no higher than Arm 0, positive reference hits |

These pilot thresholds are design choices. They were fixed after inspecting prior work, before any GPU trial. No statistical significance or natural-language generalisation is implied. Failure stops escalation. No code in this release launches a longer stage.

## Evidence files

`config.json` pins source, training, inputs and annotations. Each arm and seed has a compressed JSON-lines file with text hashes, predictions, counters, timing and raw power points, plus a summary by length, branch and intervention. `results.json` contains summaries and individual gate failures. `teardown.json` records zero allocated and reserved bytes in the worker allocator. It cannot certify whole-board idleness after exit.

Timing includes parser, copies, recurrent encoding, attention, head, graph transitions and final read. `prefill_ns` is encoder plus head and ledger time. The parser is separate. Terminal question encoding belongs to prefill. Decode is the answer read or spelling step. Warm-up, training, fixture construction, replay scoring and writing files are outside the measured interval. NVML integrates board milliwatts over monotonic nanoseconds with trapezoids, including endpoint samples. Timing includes the sampler. Per-case sensor lag and fixed arm order limit precision.

## Rebuilding archival evidence

The release is self-contained for all ordinary checks and benchmark runs. The optional commands below require the original trusted #102 study and its original data dependencies. Run the importer in a scratch copy because it replaces the archive. It verifies head hashes and extracts recorded events without loading a backbone. The second command loads the original selected heads on CPU and checks their saved parity features.

```sh
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0
python3 -I -B import_102.py <trusted-local-study>
"$TORCH_PYTHON" -I -B audit_102_heads.py <trusted-local-study>
```

`fixtures/source.json` records original file digests for the frozen background material. A matching checksum establishes byte identity to the pinned local material. It cannot attest a clock or reproduce past device measurements.
