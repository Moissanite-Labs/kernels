# Non-erasing reversible graph conservation

This study proves conservation laws for weak combinatory graphs and defines a reversible graph machine with exact rollback costs. Two standalone verifiers check finite cases, graph inversion and a bounded proposal gate.

**NO_FORCED_LINK.** The results concern finite terms, mathematical machine states and a specified finite proposal distribution. They do not establish claims about deployed inference, hardware energy, physical heat or speed.

## Contents

| File | Purpose |
|---|---|
| `NONERASING_SKI_REVERSIBLE_GRAPH_THEORY.md` | Proofs, machine definition, exact costs and scope |
| `RECURSIVE_WHY_PEEL_NONERASING_SKI_GRAPH.md` | Four challenges to the initial explanations |
| `NONERASING_SKI_REVERSIBLE_GRAPH_AUDIT.md` | Independent implementation and proof review |
| `NONERASING_SKI_GRAPH_RECEIPT.md` | Recorded verification results |
| `verify_nonerasing_ski_graph.py` | Primary exact checks |
| `verify_nonerasing_ski_graph_independent.py` | Independent exact checks |
| `SHA256SUMS.txt` | Integrity hashes for all other shipped files |

## Reproduce

Run these commands from this directory with Python 3.10 or later. No third-party packages, external data files or network access are needed.

```sh
python3 -I -B verify_nonerasing_ski_graph.py
python3 -I -B verify_nonerasing_ski_graph_independent.py
sha256sum -c SHA256SUMS.txt
```

Each verifier also runs with `-I -O -B` and `-I -B -W error`. Stdout is byte-identical across all three modes, stderr is empty and no bytecode cache is created.

## Scope

The proofs cover the stated unbounded claims. The computations check finite domains and do not replace those proofs. The proposal gate guarantees only the specified local invariant under its trusted controller. It does not certify semantic truth or progress.
