# Reproduction

## Shipped CPU verification

Run from this directory with CPython 3.10 or newer. No GPU, third-party package or network access is required.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
sha256sum --check --strict SHA256SUMS
python3 -I -B verify_study.py
python3 -I -B verify_study.py --core
python3 -I -B mutate_study.py
python3 -I -B run_r4.py
```

Full verifier mode checks the compact evidence, manifest, seals, payload hygiene, leak patterns, source rules, mutation ledger and R4 receipt. `--core` checks only the compact evidence. The mutation command compares a fresh campaign with `MUTATIONS.json` without changing files.

The R4 contract runs both tools under `-I -B`, `-I -O -B` and `-I -B -W error` with CUDA hidden. Every run must exit 0, write zero stderr bytes and produce byte-identical stdout for that tool. `run_r4.py` recomputes `R4.json` and compares it byte-for-byte.

To regenerate the receipts and seal after an intentional evidence change, use this order:

```bash
python3 -I -B mutate_study.py --collect
python3 -I -B run_r4.py --collect
python3 -I -B seal.py
```

## Evidence checks

The verifier recomputes clean and poisoned hit counts, seed pooling, multi-hop results, decoy commits and exposed losses from `LONG.csv` and `LONG_SEEDS.csv`. It cross-foots the 2,755 detailed poison failures and checks the 256K SPANCONF-32 result.

It recomputes serving throughput, latency, energy, efficiency, strict wins and pooled measurements. It checks the B=128 headline of 342,537 tok/s, 57.26x throughput and 78.23x tokens per joule, plus 15/15 individual and 5/5 pooled wins.

Clause checks cover selected-head OOD AUROC, the 0.7073 clause-length control, oracle-threshold FPR floors, locked epochs and thresholds, fit minima, frozen component hashes, split identities, masked-skeleton overlaps, minimal pairs and 0/288 learned retractions per cue.

Archive checks cover 11,520 unique prompts, zero losses, both grids, G5 controls and all 1,440 suffix rows. Parity checks cover 162 bulk rows, 45 graph rows and nine CPU-reference rows with zero discrete differences. Worker checks cover chronology, cleanup and board-energy derivations.

## Mutation suite

The standalone campaign has exactly 613 unique cases: 84 inventory faults, 141 semantic faults, 358 canonical CSV faults and 30 manifest, seal, hygiene, source, device, decision and receipt faults. Every case must raise an explicit verifier rejection. The released result is 613 attempted, 613 killed and 0 survivors.

The campaign mutates in-memory copies only. `--collect` writes the receipt after every case passes the kill criterion. Normal mode recomputes the campaign and rejects any receipt drift.

## Omitted evidence and GPU boundary

Model weights, checkpoints, binaries, `raw/` captures, `build/` files, logs, caches and the registered brief are not distributed. WEIGHTS=0. Full GPU re-execution requires those omitted artifacts, the parent inputs and a compatible GPU. It is not reproducible from this compact directory alone.

`DEVICE_OPS.csv` is replaced by `DEVICE_OPS_SUMMARY.csv`. The omitted trace has 8,076 rows, 3,187,176 bytes and SHA-256 `9f1dfb17e88f4f631541c19dbd351c074062742618904d27847d10ffc25c20e8`. The summary has 75 worker rows plus one `ALL` row. `RAW_OMISSIONS_PROVENANCE.json` pins the raw hash, row count, byte count and canonical summary hash.

The public preregistration is sanitized and separately sealed. Its `sanitization.original_sha256` field preserves the original registered hash pinned by `LOCK.json`. Protocol, threshold and result fields are unchanged. Local SHA-256 receipts are not externally signed timestamps.

Seed 0 in summary CSVs denotes pooling. Empty conditional rates denote empty risk sets. The two archive grids overlap at 4K, so unique archive totals use `ARCHIVE.csv` once rather than adding both grid totals.
