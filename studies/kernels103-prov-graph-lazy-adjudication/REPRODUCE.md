# Reproducing the provenance graph study

## Verify this bundle on CPU

From this directory, with any Python 3.10 or later:

```sh
export CUDA_VISIBLE_DEVICES=""
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
sha256sum -c SHA256SUMS.txt
```

All three commands must exit 0. The verifier and mutation suite also pass under `-I -O -B` and `-I -B -W error` with byte-identical output and zero stderr.

The verifier uses only the Python standard library. It loads no model weights, never touches the GPU and makes no network calls. It recomputes every published table from the shipped CSV files and checks the internal identities of the JSON receipts.

## What the verifier checks

1. SHA256SUMS.txt covers every shipped file exactly once and every hash matches.
2. No shipped Python file contains a bare assert. No weight files are present.
3. QUERIES.csv (7,416 arm rows) recomputes every row of BY_SUITE.csv, BY_HOP.csv, BY_SEED.csv and BY_CONDITION.csv.
4. SCALING_512K.csv recomputes from QUERIES.csv and HARDWARE.csv at each of the five OOD lengths.
5. HARDWARE.csv rows satisfy their internal identities and BOARD_TOTAL.json satisfies its own.
6. STAGE1_VERDICT.json gates K1 through K4 are re-derived from the recomputed tables.
7. FRAME_AUDIT.csv has 72 paired rows and cross-references QUERIES.csv for the P1_PrevCtx arm.
8. CAUSALITY.json records zero prefix drift.
9. GPU_TEARDOWN.json records zero allocated bytes, zero reserved bytes, zero OOMs and WEIGHTS=0.
10. MUTATIONS.json records 247 of 247 mutations killed with zero survivors.
11. R4_PARITY.json records six runs with zero exits and zero stderr bytes.

## What the mutation suite checks

`mutate_study.py` first confirms the clean bundle passes the verifier, then applies 65 semantic negative controls. These cover corrupted manifest hashes, flipped hit labels, broken accounting identities, tampered gate values, altered power totals, corrupted teardown records and drifted parity receipts. Every mutant must be rejected.

## Evidence files

- `QUERIES.csv` is the scored population: 7,416 rows across 5 suites, 9 arms, 3 seeds and 5 lengths.
- `BY_SUITE.csv`, `BY_HOP.csv`, `BY_SEED.csv` and `BY_CONDITION.csv` are aggregated metrics. Avoid adding pooled and constituent rows.
- `SCALING_512K.csv` gives per-length scaling, memory and energy for the clean OOD branch.
- `CANDIDATE_AUDIT.csv` records whether the target was among the proposed candidates and how many choices competed.
- `FRAME_AUDIT.csv` pairs the discourse framing decisions by seed and trial.
- `HARDWARE.csv` separates live ingest, live queries, grid queries and the isolated diagnostic.
- `OUTPUTS.json.gz` holds one record per stream with query traces, logits and timings.
- `DOC_*.json.gz` holds raw pointer records for the discourse framing documents.
- `NVML.json.gz` contains raw monotonic nanoseconds, milliwatts and board bytes.
- `BOARD_TOTAL.json` summarizes whole-run board energy.
- `GPU_TEARDOWN.json` records the resource teardown state.
- `CAUSALITY.json` records prefix drift checks.
- `STAGE1_VERDICT.json` records the gate results and final decision.
- `PREREGISTRATION.json` records the sealed experimental design.
- `MUTATIONS.json` records the mutation testing receipt.
- `R4_PARITY.json` records the three-mode parity receipt.

## Scope

The original experiment ran on an NVIDIA GeForce RTX 3080 Laptop GPU with a frozen offline BF16 Qwen2.5-1.5B-Instruct backbone. The CPU verifier cannot recreate the neural computation from its saved outputs; the original GPU observations are the evidence for those steps. Timing, energy, allocator peaks and wall-clock fields are run-specific.
