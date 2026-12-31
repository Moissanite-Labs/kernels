# Deterministic graph-state inference layer (exact symbolic reference)

Exact, deterministic reference code for a graph state that serves late queries and noisy cycle observations. Standard library Python only: no weights, no data downloads, no third-party modules. Full theory and proofs are in `MANUSCRIPT.md`.

## Problem statement

A typed table holds mutable facts (one live destination per key and relation) while a separate spanning forest holds additive constraints over the field `Z/65521Z`.

The layer must answer queries that arrive long after the writes, merge equation shards in any order without losing the first contradiction, and recover an exact cycle residual when each observation carries arbitrary vertex offsets plus a single faulty lane.

## Reference semantics

`Graph(n, r)` covers vertices `0..n-1` and relations `0..r-1`. Events carry a strictly increasing nonzero stamp, unique across shards. Writes replace one table row; guarded drops clear a row only on an exact object match.

Equation insertion maintains a union-find forest with potential differences modulo 65521. A component is consistent exactly when every signed fundamental cycle sum vanishes, and the earliest bad chord by stamp is the certificate.

Compaction `C` keeps all component-joining edges plus the first inconsistent chord per final component, at most `n` records, and `C(A union D) = C(C(A) union C(D))` for disjoint stamped shards.

## Lower bounds for attention readers

Two exact bounds constrain any reader that must answer late queries from a fixed prefix summary.

The prefix-bit bound: each of three late-query families (current facts, joins, consistency) requires at least `m` accessible bits across a query-independent prefix boundary, so at least `2^m` states are necessary and `m` stored bits attain the bound.

The sign-readout bound: if all `m` suffix decisions are signs of a fixed affine map `A z(x) + c`, then `rank A >= m`.

Both are walls for fixed decision maps; adaptive decoding, rescanning or a growing cache invalidate an unrestricted attention impossibility claim.

## Finite-precision attention wall

`null_finprec_attention.py` computes the exact signal-to-noise degradation wall with stdlib ints and Fractions only, over 8 pre-registered seeds. For quantized-logit widths `b = 2, 4, 8, 12, 16` the median wall `N*` is `2 / 5 / 153 / 2068 / 20651` events: beyond that many events the quantization noise logit can match or beat the signal logit.

## Executable checks

`verify_graph_det_layer.py` runs 469,103 checks, including 12 invalid-input rejections, exhaustive traversal oracles over all 4,096 length-four lists from eight signed edges, and all 2,401 length-four edit tapes.

`verify_graph_det_independent.py` is a from-scratch independent oracle adding 229 checks with zero shared code, and `compare_graph_oracle.py` adds 67,392 differential state checks between the two implementations.

All three run deterministically under `-I -B`, `-I -O -B` and `-I -B -W error` with zero stderr and no `__pycache__`.

Controls: rotating first-hop destinations preserves the destination multiset and breaks 128 of 128 strict paths, while the shuffled-edge null breaks 0 of 128.

In the 65,536-event matched needle pair the graph, fixed table and full cache each score 2 of 2, while the rounded pool, four buckets and last-32-events FIFO each score 1 of 2.

The noisy fold retains the original five probes on the selected edges: 1,572,864 wire bytes compact to 768 certificate bytes with first bad stamp 32,772.

## Files

| File | Role |
| --- | --- |
| `graph_det_layer.py` | Reference implementation: typed table plus union-find forest |
| `verify_graph_det_layer.py` | Primary verifier, 469,103 checks |
| `verify_graph_det_independent.py` | Independent oracle, 229 checks, zero shared code |
| `compare_graph_oracle.py` | Differential driver, 67,392 state checks |
| `probe_fold.py` | Noisy shard merge retaining raw probes |
| `fabric_trace.py` | Synthetic owner-routing transport trace |
| `gen_adversarial_chains.py` | Adversarial event-chain generator |
| `null_finprec_attention.py` | Exact finite-precision attention wall |
| `scramble_edges.py` | Topology-breaking shuffled-edge null |
| `lint_exact_source.py` | Static exactness gate (no floats, no bare asserts) |
| `MANUSCRIPT.md` | Full theory, theorems and packed kernel contract |
| `SHA256SUMS.txt` | Checksums over all shipped files |

## Verification

```sh
python3 -I -B verify_graph_det_layer.py
python3 -I -B verify_graph_det_independent.py
python3 -I -B compare_graph_oracle.py
sha256sum -c SHA256SUMS.txt
```

## Scope

Exact symbolic reference only. No learned extraction, no GPU kernel and no hardware speedup is claimed or measured here. The packed kernel contract in `MANUSCRIPT.md` is design bytes for a future fixed-capacity implementation.
