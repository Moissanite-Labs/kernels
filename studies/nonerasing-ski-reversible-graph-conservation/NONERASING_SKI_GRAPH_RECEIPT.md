# Non-erasing graph verification receipt

Both standard-library verifiers passed `-I -B`, `-I -O -B` and `-I -B -W error`.
Per verifier, stdout was byte-identical across modes. Each run exited 0 with 0 B stderr. PYCACHE=0.

| Verifier | Stdout bytes | Stdout SHA-256 |
|---|---:|---|
| `verify_nonerasing_ski_graph.py` | 775 | `6972fd6e23de0cd49f6bc2003dace1630e8c3718ddfdbe31487074554da7c3b0` |
| `verify_nonerasing_ski_graph_independent.py` | 655 | `19c11dd390ed581e3cf4b3efc861f90ac0ea4e994f8c250c473142bf854d397a` |

Eight bases, 45,252 basis-indexed trees through four leaves, 24,910 legal contractions and exact rollback.
Each linear frame reuses 160 bits of arena storage. Projected terms can merge.
The bounded gate accepted 1 of 27 matched readouts with zero committed violations.
**NO_FORCED_LINK** for deployed inference or physical energy.
Verify all other shipped artifacts with `sha256sum -c SHA256SUMS.txt`.
