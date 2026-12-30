# Stage 1 GPU evidence

The original GPU outputs are config.json, results.json, teardown.json and 24 pairs of per-seed, per-arm summary JSON and compressed JSON Lines. execution.log records the guarded invocation output and the immediate post-exit checks. The harness remained sealed. No weights were retained.

All analysis here runs on CPU using the adjacent stage1_harness. From this directory the following commands reproduce the audit and derived tables. Re-running overwrites the derived files. Verify the manifest before doing so.

```sh
sha256sum --check --strict --quiet SHA256SUMS
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python3 -I -B audit.py
python3 -I -B tables.py
python3 -I -B diagnostics.py
python3 -I -B pairs.py
python3 -I -B validate.py
```

- audit.json contains metrics for arm and bank, arm and bank and branch, and each seed-length combination with and without branch. Each group key is space-separated. Training context counts were reconstructed from labelled training blocks. The spelling histograms are for B.
- Each row in case_audit.jsonl.gz holds case key, arm, hop count, target, answer, parsed query, first strict outcome and a list of tail edits. Each edit holds zero-based clause index, kind, gold operation and triple, predicted operation and triple, prior value at the gold key and realised effect. The original logs retain every proposed action and priority. Relation integers 0, 1, 2 mean mentor, friend, partner.
- gate_matrix.csv and pass_counts.json give numeric gate checks. Only arms 1, 2, 3a and 3b can advance. The reference, controls and B string-only cells are descriptive. replays.csv carries all four binding and policy combinations plus the Arm 0 locked comparison. Only actual_locked is online.
- branches.csv gives counters by arm, seed, bank-length and branch. Empty fields are unrecorded or inapplicable. Use the denominators in the same row. paired_negatives.csv compares each false update with its matched clean path. Suppressing prose or correcting a query in audit.py is a post-run diagnostic on frozen predictions.
- energy.json totals timed serving only. NVML board joules are twice_pj divided by 2e12. Board watts use total joules divided by total sampled seconds. energy_wh_run is board joules divided by 3600. No valid whole-system reading was supplied.
- The Markdown sections are components of the report in the parent directory. The report and peer draft have a separate manifest there.
