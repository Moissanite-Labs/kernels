# Reproducing and verifying this release

This directory is self-contained. The verifier and mutation suite run with the system Python 3, standard library only, no GPU, no third-party packages, no network access and no files outside this directory.

## Checking the shipped release

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
sha256sum -c --quiet SHA256SUMS
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
```

verify_study.py recomputes every headline quantity in REPORT.md from the shipped CSVs: the OOD AUROC means, the conditional false-write rate 87/707, contrast recall 486/576, both retraction F1 values, and the exact octet counts.

It recomputes the 161/576 to 533/576 historical rescue with 0/4,520 decoys committed, the 15/72 learned-pointer collapse with 215/216 pointer first misses, the 112,236 and 112,237 token full-KV boundary, the flat 824.73 MiB GATE allocation through 256K, the zero counterfactual and parity differences, and the interrupted-attempt exception.

It also checks the SHA256SUMS manifest, the seal hash chain, the split quarantine against the preregistered separation, the frozen weight digests, the omission provenance against the locked artifacts, the R4 receipt, the mutation inventory, and scans every shipped file for host paths, internal identifiers and prohibited punctuation.

mutate_study.py injects several hundred distinct corruptions in memory and requires zero survivors. Run without arguments it compares the live run against MUTATIONS.json; with --record it rewrites that inventory.

## Determinism protocol (R4)

Each script is run three times and the stdout must be byte-identical with zero stderr bytes and exit status 0:

```bash
python3 -I -B verify_study.py
python3 -I -O -B verify_study.py
python3 -I -B -W error verify_study.py
python3 -I -B mutate_study.py
python3 -I -O -B mutate_study.py
python3 -I -B -W error mutate_study.py
```

All runs use CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE=1 and LC_ALL=C. R4_PARITY.json records the flags, exit status, stderr byte count, stdout text and stdout SHA-256 of each mode. The verifier checks that receipt on every run.

## New measurements

The shipped release cannot regenerate raw measurements: the raw event tapes, build receipts and weight files are omitted and recorded in RAW_OMISSIONS_PROVENANCE.json.

New measurements require the original GPU environment: an RTX 3080 Laptop GPU, BF16, the offline model cache holding HuggingFaceTB/SmolLM2-360M at revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 and Qwen/Qwen2.5-0.5B at revision 060db6499f32faf8b98477b0a26969ef7d8b9987 (file digests are pinned in PREREGISTRATION.json), the resource guard with a 9 GiB host minimum, and the reference source in this directory.

The full-KV search intentionally catches allocation failures and can take several minutes. All GPU jobs are serial. Compilation and token counting are CPU-only.

## Data layout notes

- Each checkpoint receipt hashes the sorted parameter names followed by a NUL separator and raw contiguous BF16 bytes. Tied output weights occur once.

- The omitted raw model and seed files hold only learned probes, train standardization and the Smol pointer. The .val and .logits files are little-endian float32 in pooling, head, layer, clause and class order.

- Event records are five little-endian int64 fields for source, reversed chain in two-bit relation codes, destination, float32 margin bits and gate decision.

- Each parity capture contains 80 pairs of eight clauses per seed. Local hashes and timestamps provide change detection, not independent timestamp attestation.
