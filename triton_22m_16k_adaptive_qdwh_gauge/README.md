# Triton 22.3M 16K Scaling + Adaptive NS5->QDWH6 + Kalman-Reset Pre-RoPE 2-Bit Gauge + MW [257,263] ECC (RTX 3080)

Live NVIDIA GeForce RTX 3080 Laptop GPU (`sm_86`, 8 GiB) study shipping four results together:

1. **22.34M-param 16K context scaling** (`Triton-PureDelta + TokenLevel_TriMemory`, O(1) KV =
   266 KiB) vs matched `ALiBi-SDPA-22M`: `168k / 173k / 172k tok/s` at `318 / 422 / 627.2 MiB`
   for `4K / 8K / 16K` (`3.37x` faster, `7.00x` less VRAM at 4K) while `ALiBi-SDPA` OOMs
   (`>8 GiB`) at both `8K` and `16K`. 16K mixed `A+B+C+D` stream: `-7.84` BPB
   (`11.65 -> 3.80`) and `100.0%` verbatim recall (`46/46`, pure-A drift `+0.016`).
2. **Adaptive `NS5 -> QDWH6` polar optimizer**: a `0.02 ms` Frobenius-energy trigger promotes
   to QDWH6 only on stiff spikes — `221.3 ms` vs pure QDWH6 `1152 ms` (`5.20x` faster) with
   `6/6` exact spike hits and `|s-1| = 4.82e-13` where pure NS5 collapses (`0.9999`).
   Plus an `L=24` XSA showdown: `NegTanh(g=-0.35)` explodes `1342.8x` vs bounded
   `Contractive-WY(g=0.50)` (`2.98e-8` Sherman-Morrison inversion error).
3. **Fused Triton strictly-causal MAP-reset Kalman Pre-RoPE 2-bit gauge** (`8K`/`16K`): cures
   the naive Boxcar-EMA 48-token jump transient (`0.911 / 0.928`) via a strictly-causal MAP
   reset (`||innov||^2 > 1024 -> mu = (36/37)*k_pre`), reaching `1.0000` (`1024/1024`) at both
   `8K` and `16K` vs Post-RoPE `0.268 / 0.206`, with a `7.11x` (`64/9`) KV cut, `36.92x` MSE
   cut, and `70.76x` FrozenDrift cut.
4. **Paired `MW[257,263]` `d_min=3` ECC RRNS guard**: `4.08x` faster than FP64 with `20/20`
   bit-exact single-channel GPU fault repair vs the old `[157,163]` engine's `20/20` ambiguous.

**Scope:** single-host laptop GPU measurements in an uncontrolled thermal/boost environment;
**not** claimed as controlled datacenter benchmarks (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`).
`WEIGHTS=0` (no binary weights or checkpoints); PyTorch VRAM after teardown = `0 B`.

## Files

| File | Purpose |
| :--- | :--- |
| [`triton_22m_16k_adaptive_qdwh_gauge.py`](triton_22m_16k_adaptive_qdwh_gauge.py) | Live GPU Triton benchmark/kernel suite (Part 1 22M 16K scaling, Part 2 adaptive polar + XSA, Part 3 Pre-RoPE 2-bit gauge + MW ECC, Part 4 adversarial traps + cohort meta-rubric) |
| [`verify_22m_16k_adaptive_qdwh_gauge_cpu.py`](verify_22m_16k_adaptive_qdwh_gauge_cpu.py) | Pure-stdlib CPU-only deterministic verifier (11 checks, exact `Fraction` oracles, zero GPU) |
| [`benchmark_results.json`](benchmark_results.json) | Captured live GPU results audited by the CPU verifier |
| [`REPORT.md`](REPORT.md) | Full technical report with tables and honest failure boundaries |

## Dependencies

- Python 3 + PyTorch + Triton + numpy (GPU suite only; the CPU verifier is 100% stdlib).
- The GPU suite imports two sibling kernel modules that must be importable on the Python
  path (same directory or `PYTHONPATH`): `triton_wy_deltanet_hybrid.py`
  (function `triton_hybrid_wy_delta`) and `triton_ecc_rrns_token_trimemory.py`
  (MW ECC RRNS engine, NS5/QDWH6 polar kernels; see `../triton_mw_ecc_rrns_token_trimemory/`).

## Verification (CPU only)

```bash
python3 -I -B verify_22m_16k_adaptive_qdwh_gauge_cpu.py          # mode 1
python3 -I -O -B verify_22m_16k_adaptive_qdwh_gauge_cpu.py       # mode 2 (optimized)
python3 -I -B -W error verify_22m_16k_adaptive_qdwh_gauge_cpu.py # mode 3 (warnings as errors)
```

All 3 modes exit `0` with `0 B` stderr and **byte-identical stdout**
(SHA-256 `bdca455f85866739b083ded3bd16c651734cbd83ae88bddb161079961d371c3e`):
**11/11 PASS**, `6/6` traps fired, `0` bare `assert` statements in both `.py` files,
`0` host-path leaks, `WEIGHTS=0`. The GPU suite itself is **not** run as part of
verification (CPU verifier only); `python3 -m py_compile triton_22m_16k_adaptive_qdwh_gauge.py`
passes as a syntax check. To reproduce the live numbers on GPU hardware, run
`python3 triton_22m_16k_adaptive_qdwh_gauge.py` (requires the dependencies above and a
CUDA GPU); it writes `benchmark_results.json` next to the script.
