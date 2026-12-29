# Host RSS Safety Cap Amendment

- Prior `PREREG_SHA256SUMS` SHA-256: `8b3b5d0e22de57f571b3b5e10646154456effbdd2bc4d8200f9613ab991f64b8`
- Amended `PREREG_SHA256SUMS` SHA-256: `882c65eb8ab01c41ad38c29d494fa74b75c643fa1c99d2eecb03b62b7984223e`
- Exact change: raised GPU-mode `ru_maxrss` host safety ceiling in `runtime.py:129` and `run_gpu_bench.py:139` from `2 GiB` (`2**21` KiB, inherited from CPU-only worker limit) to `6 GiB` (`6*2**20` KiB) because PyTorch 2.15 + CUDA 13.2 + Triton 3.9 LLVM JIT exceeds `2 GiB` host RSS during initial SM_86 kernel compilation (`STAGE1_VERDICT_aborted_rss2gib.json`). CPU smoke retains `2 GiB`.
- Unchanged: `PREREG.md`, `GRAPH_PROTOCOL.md`, `verdict.py`, all models, seeds, data, and scientific kill gates `KG-1..KG-6`.
