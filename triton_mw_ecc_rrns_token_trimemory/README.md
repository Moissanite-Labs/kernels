# Triton MW `[257,263]` ECC RRNS + Token-Level Tri-Memory + QDWH6 vs NS5 (RTX 3080)

Live NVIDIA GeForce RTX 3080 Laptop GPU (`sm_86`) study shipping three results together:

1. **Token-Level Tri-Memory router (10.84M params, T=8192)** that cures the mixed-document
   boundary (`A_mix`) failure of sequence-level gating: mixed-stream BCD-segment BPB
   `8.512 -> 3.326` (`-5.19`) with `100.0%` verbatim key recall and only `+0.0282` pure-A
   drift, via a 3-tier design (PureDelta-C32 working state + Pre-RMSNorm LaxEq+SNR verbatim
   hash engram + O(T) causal sliding-window dual-gram/prototype-ball graft router).
2. **Mandelbaum–Watson `[257, 263] > 251` `d_min=3` single-channel SDC-correcting Triton
   RRNS**: `0.81 ms` clean end-to-end (`4.12x` faster than FP64 `3.35 ms`, where FP64 dies
   with `rel_err = 2.378` at kappa = 1e19), plus a cold bit-exact repair kernel that
   recovers **50/50 (100%)** live single-channel GPU faults in `0.58 ms` where the old
   `[157, 163]` (`d_min=2`) engine aliases 25/50, with an honest 20/20 two-channel
   Singleton-bound wall.
3. **QDWH6 vs NS5 (Muon) polar orthogonalization showdown** on live GPU: NS5 wins on speed
   for kappa <= 1e2 but collapses (`|s-1|_inf ~ 0.99`) at kappa >= 1e4 while QDWH6 stays
   at `~5e-13`.

**Scope:** single-host laptop GPU measurements; uncontrolled thermal/boost environment,
not claimed as controlled datacenter benchmarks (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`).
`WEIGHTS=0` (no binary weights or checkpoints); PyTorch VRAM after teardown = `0 B`.

## Files

| File | Purpose |
| :--- | :--- |
| [`triton_ecc_rrns_token_trimemory.py`](triton_ecc_rrns_token_trimemory.py) | Live GPU Triton benchmark/kernel suite (Part 1 tri-memory router, Part 2 MW ECC RRNS, Part 3 QDWH6 vs NS5, Part 4 adversarial traps + cohort meta-rubric) |
| [`verify_ecc_rrns_token_trimemory_cpu.py`](verify_ecc_rrns_token_trimemory_cpu.py) | Pure-stdlib CPU-only deterministic verifier (9 checks, exact `Fraction` oracles, zero GPU) |
| [`benchmark_results.json`](benchmark_results.json) | Captured live GPU results audited by the CPU verifier |
| [`REPORT.md`](REPORT.md) | Full technical report with tables and honest failure boundaries |

## Dependencies

- Python 3 + PyTorch + Triton + numpy (GPU suite only; the CPU verifier is 100% stdlib).
- The Part-1 backbone imports the Hybrid Triton WY DeltaNet kernel
  (`triton_wy_deltanet_hybrid.py`, function `triton_hybrid_wy_delta`), which must be
  importable on the Python path (same directory or `PYTHONPATH`). The RRNS ECC and
  QDWH6/NS5 parts are self-contained.

## Verification

```bash
python3 -I -B verify_ecc_rrns_token_trimemory_cpu.py          # mode 1
python3 -I -O -B verify_ecc_rrns_token_trimemory_cpu.py       # mode 2 (optimized)
python3 -I -B -W error verify_ecc_rrns_token_trimemory_cpu.py # mode 3 (warnings as errors)
```

All 3 modes exit `0` with `0 B` stderr and **byte-identical stdout**
(SHA-256 `dd46ebd438bacb9b5cefdc307682aff36abccd96ddf988dfee5f2b749c3edb6d`):
**9/9 PASS**, `0` bare `assert` statements in both `.py` files, `0` host-path leaks,
`WEIGHTS=0`. The GPU suite itself is not run as part of verification (CPU verifier only);
`python3 -m py_compile triton_ecc_rrns_token_trimemory.py` passes as a syntax check.

## Headline Results

- **P1 (tri-memory):** `TokenLevel_TriMemory` mixed-8K BCD segment `3.3258` BPB vs
  sequence-level gate `8.5117` (`-5.19`), verbatim recall `100.0%` vs `1.9%`, E2E
  `32.03 ms`; Pre-RMSNorm LaxEq+SNR engram holds `+0.0000` drift under an `alpha=12.0`
  hash-saturation attack where Post-RMSNorm corrupts to `14.70` BPB.
- **P2 (MW ECC RRNS):** `[257,263]` `d_min=3` gives `50/50` bit-exact single-channel SDC
  repair (`0` ambiguous aliases) at `4.12x > FP64`; old `[157,163]` recovers only `25/50`
  with `25/50` ambiguous aliases; 2-channel faults exceed the `t=1` Singleton bound 20/20
  (honest wall, documented).
- **P3 (QDWH6 vs NS5):** at `d=512`, NS5 fp32 `|s-1|_inf` is `0.99` at kappa `1e4`/`1e6`
  while QDWH6 stays `5.95e-13`/`6.59e-13`; NS5 remains ~70x faster when kappa <= 1e2 and
  exact orthogonality is not required.
