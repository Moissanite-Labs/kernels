# Fused Triton BAOAB-S2 + Sp(2) Cayley + Hopf, 512M Cuckoo, and BPT=21 Serial X->Z qLDPC Benchmarks

Benchmarks from a live single-GPU hardware capstone run on a local SM_86 8 GiB consumer laptop GPU (uncontrolled laptop hardware; not claimed as controlled datacenter benchmark).

## Contents

- `triton_fused_baoab_sp2_512m_bpt21_serial_xz.py`: GPU benchmark runner (Triton + PyTorch). Not executed in CI; requires a CUDA GPU.
- `verify_fused_baoab_sp2_512m_bpt21_cpu.py`: pure-stdlib CPU exact-Q and algebraic verifier (12 checks). Run with:
  - `python3 -I -B verify_fused_baoab_sp2_512m_bpt21_cpu.py`
  - `python3 -I -O -B verify_fused_baoab_sp2_512m_bpt21_cpu.py`
  - `python3 -I -B -W error verify_fused_baoab_sp2_512m_bpt21_cpu.py`

  All three modes exit 0 with empty stderr and byte-identical stdout (SHA256 `a0ed9208ab12eafe972e85c5740a4f09d4fd7be8334919f68d3133ae15def9da`).
- `fused_baoab_sp2_512m_bpt21_results.json`: raw benchmark results.
- `FUSED_BAOAB_SP2_512M_BPT21_REPORT.md`: full report with all tables and honest negatives.
- `SHA256SUMS.txt`: SHA256 of every file in this directory (relative paths).

## Headline results

1. Fused Triton BAOAB-S2 + zero-inversion 10D Sp(2) Cayley router + S^3->S^2 Hopf readout: hand-derived Triton forward+backward matches PyTorch autograd (fwd max err 4.77e-07, bwd max err 1.34e-05) at 8.68x lower step latency (58.640 ms -> 6.756 ms).
2. Live 536,870,912-token (512M) 30-bit Cuckoo-4 stream: flat VRAM 829.6 -> 829.8 MiB (+0.2 MiB delta) while the O(T) KV cache would need 7,168 GiB and the O(T^2) mask 8.00 EiB; 16 MiB K=2M mixed-age eviction recovers 95.77% old recall at 100% load vs 88.78% for the legacy conditional-stop policy.
3. Live 20,300,000-shot 7-code qLDPC decoder benchmark (BPT=21 [[168,18,14]] among them): 0 syndrome mismatches, 0/64 CPU/GPU OSD parity mismatches; 1-Pass Serial X->Z cuts depolarizing LER 1.71x-2.19x at p=0.03, 2-Pass X<->Z delivers 6.00x-13.38x.

Honest negative: at 2.1M params the LayerNorm-free Hopf arm (StructB Conv45 6.0815 / Prose Conv45 3.8631 BPB) is beaten by both gated_w37 (5.5886 / 3.6102) and dense_swiglu (5.8395 / 3.6324); collapsing the U(1) fiber phase before projection loses expressivity relative to full spinor coordinates.
