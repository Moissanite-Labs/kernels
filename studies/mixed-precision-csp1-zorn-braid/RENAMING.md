# Publication renaming and seal preservation

The live run sealed its verdict with the SHA-256 of an ordered source manifest. Publication renames files to neutral names and omits the WikiText-2 data parquets, so the original manifest cannot be recomputed from the published tree. Both manifest receipts are therefore preserved byte-identical and the published audit and runner anchor the seal to their digests:

| Receipt | SHA-256 | Sealed verdicts |
| --- | --- | --- |
| `PREREG_SHA256SUMS` (amended manifest) | `882c65eb8ab01c41ad38c29d494fa74b75c643fa1c99d2eecb03b62b7984223e` | `gpu/STAGE1_VERDICT.json` (live run) |
| `receipts/PREREG_SHA256SUMS.pre_rss_amendment` | `8b3b5d0e22de57f571b3b5e10646154456effbdd2bc4d8200f9613ab991f64b8` | `receipts/CPU_SMOKE.json`, `gpu/STAGE1_VERDICT_aborted_rss2gib.json` |

The only difference between the two manifests is the host RSS safety cap change logged in PREREG_AMENDMENT_RSS.md (two file hashes). `audit.py` accepts a verdict whose `prereg_sha256` matches either preserved receipt digest and whose phase is `complete`; it then recomputes the full verdict and rejects deliberate corruptions exactly as the original auditor did. The original audit transcripts are preserved at `receipts/audit_gpu_verdict.json` (live verdict) and `receipts/audit_cpu_smoke.json` (smoke verdict); the published `audit.py` reproduces both byte-identically.

## Retained sealed identifiers

Three identifiers are kept byte-identical because the sealed receipts depend on them:

- the control arm label `Control_Door26_OpenLoop_CSp1` in `controls.py` and in the sealed verdict JSONs (the verdict replay looks up arms by these keys);
- the request framing magic `G40!` in `graph.py` (the sealed graph oracle receipt hashes the exact request bytes, SHA-256 `617ab9ddc87013c30466311d8003af75337ca8250e8d520b525a0908b4cff860`);
- the preregistered gate names `KG-1` to `KG-6`.

## File map

| Sealed entry (original name) | Published name | Status |
| --- | --- | --- |
| `GRAPH_PROTOCOL.md` | `GRAPH_PROTOCOL.md` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `PREREG_DOOR40.md` | `PREREG.md` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `PREREG_AMENDMENT_RSS.md` | `PREREG_AMENDMENT_RSS.md` | not part of the sealed manifest; references updated |
| `DOOR40_BRAIDED_NEXTGEN_ARCH_REPORT.md` | `REPORT.md` | not part of the sealed manifest; references updated |
| `audit40.py` | `audit.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `braid40.py` | `braid.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `door30_controls.py` | `controls.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `door30_data.py` | `data.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `door30_exact.py` | `exact.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `graph40.py` | `graph.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `graph_cases40.py` | `graph_cases.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `graph_trial40.py` | `graph_trial.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `door30_groups.py` | `groups.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `micro40.py` | `micro.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `door30_models.py` | `models.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `performance40.py` | `performance.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `pilot40.py` | `pilot.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `pilot_rank40.py` | `pilot_rank.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `projections40.py` | `projections.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `quality40.py` | `quality.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `r4.py` | `r4.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `routing40.py` | `routing.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `run_door40_gpu_bench.py` | `run_gpu_bench.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `runtime40.py` | `runtime.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `scan40.py` | `scan.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `scan_checks40.py` | `scan_checks.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `schemes_door25.json` | `schemes.json` | byte-identical to sealed original |
| `training40.py` | `training.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `triton_csp1_scan.py` | `triton_csp1_scan.py` | byte-identical to sealed original |
| `triton_kalman_csp1_scan.py` | `triton_kalman_csp1_scan.py` | byte-identical to sealed original |
| `triton_z21_block_gemm.py` | `triton_z21_block_gemm.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `verdict40.py` | `verdict.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `verify.sh` | `verify.sh` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `verify_door40_cpu.py` | `verify_cpu.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `verify_door40_kernels.py` | `verify_kernels.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `verify_projections40.py` | `verify_projections.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `verify_door30_cpu.py` | `verify_reference_cpu.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |
| `verify_door30_kernels.py` | `verify_reference_kernels.py` | byte-identical to sealed original |
| `z21_octonion_linear.py` | `z21_octonion_linear.py` | content updated (imports, references, ID scrub); sealed hash preserved in PREREG_SHA256SUMS |

Additional published files with no sealed counterpart: `README.md`, `RENAMING.md` (this file), `SHA256SUMS` (manifest over the published tree), `receipts/audit_gpu_verdict.json`, `receipts/audit_cpu_smoke.json`, `receipts/CPU_SMOKE.json` (byte-identical smoke verdict), `receipts/PREREG_SHA256SUMS.pre_rss_amendment` (byte-identical pre-amendment manifest), `receipts/SHA256SUMS.original` (byte-identical pre-publication development manifest), `gpu/STAGE1_VERDICT.json` and `gpu/STAGE1_VERDICT_aborted_rss2gib.json` (byte-identical sealed verdicts).

## Data

The three WikiText-2 parquet files (Salesforce/wikitext, wikitext-2-raw-v1, snapshot `b08601e04326c79dfdd32d625aee71d232d685c3`) are not committed. Their SHA-256 hashes are pinned in `data.py` (`HASHES`) and in both preserved manifest receipts. Supply them under `data/` as `train-00000-of-00001.parquet`, `validation-00000-of-00001.parquet` and `test-00000-of-00001.parquet` to reproduce the live run.
