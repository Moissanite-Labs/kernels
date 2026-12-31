# Reproduction and evidence

## Portable verification

Run these commands inside this directory. Python 3.14 on Linux was used for
the study. The checks need no GPU, no third-party packages, no network
access and no model weights.

```sh
export WEIGHTS=0 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
sha256sum -c SHA256SUMS
python3 -I -B verify_study.py
python3 -I -B mutate_study.py
python3 -I -B run_r4.py
```

- `sha256sum -c SHA256SUMS` checks every shipped file against the manifest.

- `verify_study.py` checks the manifest, the detached seals and digest links
  of the registration-lock-opening chain, the cleanup receipt (zero weight
  files), the mutation receipt and the R4 receipt.

- It then reloads the shipped evidence CSVs, recomputes all 126 gate
  criteria and 24 gate verdicts with the original `summarize()` logic from
  `gates58.py`, and compares them cell by cell against `GATES.csv` and
  `GATE_CRITERIA.csv`.

- Full mode also confirms `REPORT.md` carries the gate table. `--core` skips
  the R4, gate-recomputation and report checks so the R4 receipt can be
  captured before those files exist; both modes print identical stdout.

- `mutate_study.py` re-runs the original 4,284-case mutation campaign in
  memory against the shipped validators and data, and checks the result
  against `MUTATIONS.json` (4,284 killed, 0 survivors, 0 crashes).

- `run_r4.py` copies the manifest files into a read-only temporary directory
  and runs both scripts under three isolated modes (`-I -B`, `-I -O -B`,
  `-I -B -W error`) with empty homes and hidden CUDA, requiring exit 0, zero
  stderr bytes and byte-identical stdout per script. The captures are
  recorded in `R4_PARITY.json`.

## What is omitted and why

`RAW_OMISSIONS_PROVENANCE.json` records every source file that is not
shipped, with its byte count and SHA-256, so the input pins sealed in
`PREREGISTRATION.json` remain checkable against that record. Recorded paths
are neutralized; digests and sizes are exact.

Three omitted files are pinned inside the sealed preregistration and carry
internal identifiers, so they cannot ship byte-identical under the zero-leak
rule: the GPU worker entry point, the GPU run guard, and the prose-source
inventory (two archived source headings match internal-codename scan
patterns).

The original verifier entry point re-derives every table by replaying that
sealed preregistration over the pinned inputs, so it cannot run in a
leak-free copy.

The staged `verify_study.py` therefore recomputes the gate verdicts from the
shipped canonical CSVs instead, and the raw event tapes ship sealed in the
manifest for independent re-derivation. No numeric result, count, timestamp
or digest was changed.

## GPU replication

Full GPU re-execution requires the omitted worker and guard scripts, the
pinned offline model snapshots listed in `MODELS.json`, CUDA with sm_86,
English libstemmer and the original runtime packages. The protocol is in
`PROTOCOL.md` and the data provenance in `DATA.md`.

Original GPU timers, votes and physical hardware cannot be recreated by a
CPU verifier; the portable commands above are the evidence audit for this
release.
