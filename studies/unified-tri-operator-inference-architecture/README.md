# Unified tri-operator inference architecture

This study proves exact storage bounds for a binary path reader and builds working code that meets them. Three operators share one inference pipeline: a causal reader proposes writes, a typed graph validates and stores them, and a catalytic transport path computes answers without permanently consuming borrowed memory. Every claim below is checked by executable Python in this directory.

## Headline results

At 65,536 binary events, the minimum persistent storage depends on which queries the reader must answer after the stream closes:

| Queries allowed | Minimum bits | What it takes |
|---|---:|---|
| Final endpoint only | 16 | A running residue modulo 65,521 |
| 63 tile boundaries | 629 | Mixed-radix packing of per-tile counts |
| Every position | 53,174 | The full edge string, which avoids substring 101 |

For the 63 boundary answers, error correction costs extra bits on top of the 629:

| Protection level | Minimum bits | Bytes |
|---|---:|---:|
| Clean read, no faults | 629 | 79 |
| Detect any one flipped bit | 630 | 79 |
| Correct any one flipped bit | 639 | 80 |
| Correct one and reject any two | 640 | 80 |

The 640-bit code was verified exhaustively: all 640 single-bit flips corrected, all 204,480 double-bit flips rejected.

## What the code does

The working evaluator reserves 3,759 bits for the implicit path layout at 65,536 events, or 4,515 bits with an explicit predecessor table. It restores every borrowed word after each query. Verification covered all 65,536 possible single dirty words, 3,072 linear DAG reads, 876 path boundary reads and 100 nonlinear arithmetic circuits. Every borrowed word returned unchanged.

A separate channel recovers the answer when noise stays below a sharp radius of 1/6. At exactly 1/6 two inputs produce identical readings and no decoder can distinguish them. Above 1/6 the nearest decoder silently picks the wrong answer.

The lossless frame codec round-trips all 65,536 word patterns bit for bit. A 64-word zero frame costs 1,232 bits against 1,024 raw. The full correction cannot deliver twelve bits per word.

For causal attention, a short-first tile schedule attains the minimum key and value reads in the direct-evaluation model. At 16,384 tokens with width 64 and tile 128, tiling saves over 17 billion scalar transfers compared to naive per-query scans while evaluating the same 134 million causal pairs.

## Scope bounds

These results hold under specific conditions. They do not generalise beyond them.

Frames must arrive intact. Flipping one bit in a zero frame silently changes a decoded word.

Retained key and value rows must stay immutable through their last read. Overwriting a saved row changed a continuation from 1 to 40/3 in testing.

The observer risk bound requires no clipping. Clipping two values into one bin gave risk 1 against a bound of 1/4.

The closed output gate must enclose the entire side computation. A diagnostic write through an alias changed squared loss by 3 with the gate closed.

Learned extraction, open-gate quality, device performance and benchmark eligibility are not measured here.

## Files

| File | Role |
|---|---|
| `tri_operator_theory.py` | Exact witnesses for precision, capacity and space bounds |
| `tri_operator_inference.py` | Path reader, catalytic transport, channel codec, frame codec |
| `frsi_long_seq_operator.py` | Attention cost model and dispatch schedule checks |
| `verify_tri_operator_independent.py` | Standalone oracle, no project imports |
| `check_tri_operator_differential.py` | Differential driver comparing all targets against the oracle |
| `refs/graph_det_layer.py` | Typed graph state machine with exact equation sorting |
| `TRI_OPERATOR_RELATIONAL_SPEC.md` | Full interface specification |
| `TRI_OPERATOR_RELATIONAL_ADDENDUM.md` | Storage optima and fault-tolerance constructions |
| `TRI_OPERATOR_INDEPENDENT_AUDIT.md` | Independent verification results |
| `TRI_OPERATOR_FINAL_REPORT.md` | Full findings report |
| `RECURSIVE_WHY_PEEL_TRI_OPERATOR.md` | Four levels of explanation with matched controls |

## Reproduce

Run each script with isolated Python. All must exit zero with empty stderr.

```sh
python3 -I -B tri_operator_theory.py
python3 -I -B tri_operator_inference.py
python3 -I -B frsi_long_seq_operator.py
python3 -I -B verify_tri_operator_independent.py
python3 -I -B check_tri_operator_differential.py
python3 -I -B refs/graph_det_layer.py
```

Each script also passes under `-I -O -B` and `-I -B -W error` with byte-identical stdout. File digests are in `SHA256SUMS.txt`.
