# Reproduction

## Shipped verification (CPU, standard library only)

Run from this directory with any CPython 3.10+ interpreter. No GPU, no third-party packages and no network access are required.

```
python3 -I -B verify_study.py            # full mode: data checks + manifest, seals, hygiene, receipts
python3 -I -B verify_study.py --core     # data checks only
python3 -I -B mutate_study.py            # 178-family in-memory mutation campaign, checks MUTATIONS.json
python3 -I -B run_r4.py                  # 3x R4 parity run of both tools, checks R4.json
sha256sum -c SHA256SUMS                  # sealed manifest over every other file
```

The R4 parity contract: each tool is executed under `-I -B`, `-I -O -B` and `-I -B -W error` with `CUDA_VISIBLE_DEVICES` empty; all three runs of each tool must exit 0, write nothing to stderr and produce byte-identical stdout. `run_r4.py --collect` regenerates `R4.json`; `mutate_study.py --collect` regenerates `MUTATIONS.json`.

## What the verifier checks

`verify_study.py` recomputes, from the shipped CSV and JSON artifacts only: every derived serving column and pooled rate; the strict win counts (15/15 paired, 5/5 pooled per reader against A-precast); the headline B=128 rates; all long-context hit counts, write accounting, suite and seed sums, the strict multi-hop subset and the shared-sentence sensitivity rows; prose suppression factors and

occupancy ranges; score AUROC from the integer concordance counts, support counts and tail crossovers; histogram pooled rows; the validation table, the S5 selection rule, the locked thresholds and the precision-recall operating points; the archive grids, G5 controls, suffix cuts and the CONTGATE loss attribution; parity, online replay, CPU reference, worker teardown and board energy; prefill

medians; the device-operation summary against the serving op counts; the preregistration/lock/test-open chronology and seals; and in full mode the SHA256SUMS manifest, WEIGHTS=0 hygiene, zero bare asserts, stdlib-only imports of the three tools, the mutation receipt and the R4 receipt.

## What is not distributed

Model weights and checkpoints, compiled binaries, `raw/` captures, `build/` logs, `.cache/`, snapshots, the registered brief, and the two multi-megabyte raw tables `DEVICE_OPS.csv` (15,012 rows) and `PR.csv` (141,009 rows).

Their exact row counts and SHA-256 hashes are pinned in `RAW_OMISSIONS_PROVENANCE.json`; `DEVICE_OPS_SUMMARY.csv` and `PR_SUMMARY.csv` are the deterministic compact summaries shipped in their place.
Full GPU re-execution of the original pipeline requires those artifacts, the pinned parent studies and an NVIDIA GPU; it is not reproducible from this directory alone.

The original 855-case mutation campaign ran against the raw evidence. The shipped `mutate_study.py` is a standalone 178-family campaign over the packaged artifacts; both killed every attempted fault with zero survivors.

The preregistration shipped here is a sanitized public copy: internal codenames, host paths and tool names were replaced with neutral labels and no protocol, threshold or result field was altered. The original registered file hash is recorded in its `sanitization` note and in `LOCK.json`'s `plan` field; `PREREGISTRATION.sha256` seals the shipped copy.
