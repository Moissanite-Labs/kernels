# Multiscale equilibrium router on a frozen ComplexSpinor core

This study adds a small learned router to a frozen byte-level language model. The router reads the frozen model's hidden states and decides when to write a fact into an external memory table, when to query that table, and which words play which roles in a relation. The core model's 2,240,256 parameters are never updated. The router adds 19,689 FP32 parameters (78,756 bytes), so the core grows by 0 bytes.

The router answers held-out questions about synthetic facts embedded in long byte sequences. On the primary archive (4,096 and 8,192 byte contexts) it answers 7,573 of 7,680 prompts correctly (98.61%). On a second grid (2,048 and 4,096 bytes) it answers 7,581 of 7,680 (98.71%). cached versus bulk serving produces zero differences across 22,368 compared positions.

## What the router does

The frozen core supplies its last normalized state minus a causal eight-byte mean. A weighted sum over the first seven letters of each completed word feeds a shared bias-free 256 to 24 projection with L2 normalization. A five-word 120 to 40 SiLU layer sees a nine-word window within the clause.

A second five-word layer applies a 200 to 40 SiLU transform to neighbor differences from the center word and adds the result to the local representation. A 40 to 6 classifier assigns roles and a 9 to 32 to 3 action head decides among no-op, write, and query. The router has no recurrent hidden state.

The inference path receives no entity lists, templates, relation dictionaries, regular expressions, or gold offsets. All lexical input comes from frozen activations.

## Key results

| Gate | What it tests | Result |
| --- | --- | --- |
| G1 | Fresh training from scratch, three seeds | 3/3 strict wins on all metrics, identical core digests |
| G2 | Held-out answer accuracy, 10 cells per grid | 10/10 cells pass, 240/240 exact causal cuts |
| G3 | Frozen checkpoints on language and phase | 0 WikiText-2 overrides, 768/768 exact phases |
| G4 | CUDA graph serving vs bulk reference | 12/12 wins, 0/22,368 serving differences |
| G5 | Matched controls and ablations | 22/22 comparisons pass |
| G6 | Mutation audit of all evidence | 118,627 mutations killed, 0 survivors |

### Answer accuracy by cell (hits out of 768)

| Context · task | Core only | Prior router | This router | Shuffled control |
| --- | --- | --- | --- | --- |
| 4096/one-hop | 0 | 737 | 764 | 37 |
| 4096/two-hop | 0 | 708 | 760 | 4 |
| 4096/three-hop | 0 | 690 | 744 | 1 |
| 4096/overwrite | 0 | 741 | 764 | 44 |
| 4096/passive | 0 | 735 | 752 | 16 |
| 8192/one-hop | 0 | 747 | 763 | 43 |
| 8192/two-hop | 0 | 726 | 758 | 3 |
| 8192/three-hop | 0 | 701 | 749 | 0 |
| 8192/overwrite | 0 | 742 | 762 | 48 |
| 8192/passive | 0 | 740 | 757 | 24 |

The core-only baseline scores zero on every cell. The shuffled control, which breaks the link between questions and answers, scores near zero. The router's gain over the prior window-based router is largest on multi-hop tasks (+54 on 4096/three-hop, +48 on 8192/three-hop, +72 on 2048/three-hop).

### Serving throughput (tokens/second)

| Batch | Core only | Frozen core + cache | This router |
| --- | --- | --- | --- |
| 1 | 2,611.9 | 3,902.1 | 1,473.1 |
| 8 | 7,290.1 | 25,759.4 | 10,388.8 |
| 32 | 5,532.7 | 103,294.0 | 36,409.8 |
| 64 | 5,649.5 | 196,707.0 | 62,712.0 |
| 128 | 5,916.7 | 326,450.4 | 96,305.9 |

## Trade-offs

At batch size 1 the router is slower than the core-only baseline (1,473.1 vs 2,611.9 tok/s) because routing adds sequential work that cannot be hidden behind parallelism. At batch 8 and above the router wins on energy per token despite lower raw throughput than the cache-only arm, because it reduces board power draw.

On WikiText-2 the router recorded 664 spurious writes across 1,572,864 positions but overrode 0 bytes. Spurious writes still matter outside this test; they consume memory table slots that could hold real facts.

The parallel scan and incremental ring use different floating-point evaluation orders. Pre-copy dense logits differ in 1,669 of 22,368 vectors (maximum absolute difference 0.0625), but greedy decisions, copied spans, and action fields match exactly.

## Reproduction

The CPU verifier checks file integrity, cross-references every headline number against the raw CSV tables, and validates the internal consistency of the evidence chain. The mutation script injects faults into in-memory copies of every evidence file and confirms each fault is detected.

```bash
sha256sum -c SHA256SUMS
python3 -I -B verify_multiscale_eq_router.py
python3 -I -B mutate_multiscale_eq_router.py
```

Both tools produce byte-identical output under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`. They use only the Python standard library and require no GPU.

Full GPU reproduction (fresh training, serving benchmarks, power measurement) requires the original training archive with frozen core weights, WikiText-2 parquet files, and an 8 GiB GPU. Those artifacts are not included in this repository. See `REPORT.md` for the complete methodology and `DEVELOPMENT.md` for the model selection protocol.

## File guide

| File | Contents |
| --- | --- |
| `REPORT.md` | Full technical report with all gates, tables, and limitations |
| `DEVELOPMENT.md` | Model selection protocol for the router architecture |
| `router.py` | Router architecture (19,689 parameters) |
| `memory.py` | External memory table with FIFO eviction |
| `prose.py` | Synthetic fact and question generation |
| `stimuli.py` | Prompt construction and pinning |
| `lengths.py` | Variable-length prompt generation |
| `precision.py` | Reduced-precision control for serving parity |
| `kernel_scan.py` | Triton kernel for dilated recurrent scan |
| `*.csv` | Raw evidence tables referenced by the report |
| `DECISIONS.json` | Machine-readable gate verdicts |
| `serving_chart.svg` | Serving throughput comparison chart |
| `verify_multiscale_eq_router.py` | CPU evidence verifier |
| `mutate_multiscale_eq_router.py` | Mutation testing script |
| `SHA256SUMS` | SHA-256 manifest of all files |
