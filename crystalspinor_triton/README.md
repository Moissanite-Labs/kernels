# Fused SL(2,C) Spinor-WY and Ewald kernels

The fused Triton path measured **211,248.88 input tokens/s** on an RTX 3080 Laptop GPU, **79.69×** the recorded unfused cuBLAS `bmm` Blelloch scan baseline. Across three matched training runs per arm, it averaged **19.7% more tokens/s** and used **17.2% less energy per token** than rotary-position scaled dot-product attention (RoPE SDPA).

Spinor-WY combines each block of spinor updates in an associative scan. It uses a bounded projective gauge for the SL(2,C) action and a custom reverse pass through the normalisation and Hopf projection. Ewald applies rank-one updates to a bank held on chip and reconstructs the intermediate states in reverse from saved innovations and chunk endpoints.

## Measured results

| Check | RTX 3080 Laptop result |
| :--- | :--- |
| Forward and backward parity against sequential references | 86/86 checks, maximum absolute error `1.8328428e-6` |
| Parity at 256 and 1,024 ticks | 24/24 checks, maximum absolute error `2.804405555778544e-6` (about `2.80e-6`) |
| Finite training and evaluation | 0 NaN/Inf in audited quantities across 15 runs and 6,750 updates |
| Linear quantisation | 0/300,959,249,112 out-of-range candidates |
| Static Q4.11 Ewald storage | 0/258,201,354,240 out-of-range candidates |
| Campaign memory | 1,269 MiB peak board memory, 0 B allocated by PyTorch after teardown, 2 MiB on the board and zero compute processes |

The `1e-30` guard protects spinor normalisation when tiny FP32 values flush to zero. The isolated trace recorded one forward and one backward launch per kernel. Static Q4.11 rounds to the nearest even code and covers `[-8, 8 - 2^-11]`.

The campaign's original per-row scaling produced 112 out-of-range candidates in 86,067,118,080 writes. The rounded FP32 reciprocal maps the first number above the positive Q1.15 endpoint back to the scale boundary. Comparing the candidate directly with both endpoints makes the scale double on that input.

The corrected row scale passed 444 pole and neighbour cases with zero error and zero out-of-range writes. A separate 1,024-tick stress test recorded 0/50,331,648 out-of-range writes per policy. The campaign command retains the original row policy for comparison. The endpoint command exercises the corrected policy.

## Architecture result

The architecture benchmark was **falsified** under the 450-update schedule. At 256 bytes, the spinor arm cost 3.52353 bits per byte against 3.37352 for RoPE SDPA. Single-key recall at 1,024 tokens was 9.38%, equal to both the shuffled-prefix and decoy controls across the three seeds.

The recall task supplied 256 times fewer labels per update than byte modelling. With isotropic 32-dimensional keys and a write gate of 1/4, 960 distractors leave less than 1/1,800 of the expected signal. At a gate of 1/64, the same calculation leaves over 62%. These are exact bounds for the stated key and gate assumptions.

Positive unity exceeded strict Q1.15 on sphere and spinor stores. Calibration coupled field gain to damping and found 0/9 held-out contraction matches. Moving the exit rotation into the loop preserved distances, so the control did not test an exit that distorts the state. A revised architecture remains pending fixes to these controls, storage bounds and recall training.

## Use and reproduce

`pcs_wy_scan_triton(u, beta, psi0)` takes FP32 CUDA tensors with layouts `[batch, time, spins, 2, 2]`, `[batch, time, spins, 2]` and `[batch, spins, 2, 2]`. The spinor's last two axes carry spinor components, then real and imaginary parts. It returns the sphere path and final unit spinor.

`ewald_delta_triton(key, query, value, beta, m0=bank)` takes FP32 CUDA inputs in `[batch, time, heads, channels]`, with scalar gates and an optional `[batch, heads, value_channels, key_channels]` initial bank. It returns the updated read path and final bank. The kernel supports up to 32 key channels and 64 value channels.

Run from this directory with Python 3.12, PyTorch, NumPy and Triton. The archived environment used PyTorch 2.15.0 with CUDA 13.2. The exact rational oracle uses only the standard library.

```sh
CUDA_VISIBLE_DEVICES="" python3 -I -B test_crystalspinor_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B test_crystalspinor_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error test_crystalspinor_cpu.py
sha256sum -c SHA256SUMS
```

For the GPU benchmark and campaign, prepare the WikiText-2 raw v1 validation and test Parquet splits from revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Save them as `validation.parquet` and `test.parquet` here. With PyArrow installed, generate the two corpus files as follows.

```sh
python3 -I -B - <<'PY'
from pathlib import Path
import pyarrow.parquet as parquet

corpus = Path("corpus")
corpus.mkdir(exist_ok=True)
for split, suffix in (("validation", "val"), ("test", "test")):
    text = parquet.read_table(f"{split}.parquet", columns=["text"])["text"]
    data = "\n".join(row for row in text.to_pylist() if row.strip()).encode("utf-8")
    (corpus / f"wikitext2_{suffix}.txt").write_bytes(data)
PY
```

Select a free CUDA device with at least 8 GiB. The benchmark validates the corpus hashes, trains from random initialisation and writes JSON results. The harness samples NVML board power and memory at 100 ms intervals. Results vary with clocks and software. The speedup uses the recorded 2,650.88 tokens/s baseline.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -I -B run_stage1c_rtx3080.py kernels
python3 -I -B run_stage1c_rtx3080.py campaign
python3 -I -B run_stage1c_rtx3080.py endpoints
```

[Archived measurements](BENCHMARK_RESULTS.json) retain the exact recorded values. Local CPU verification covered 86 numerical comparisons, six replay checks, 444 endpoint cases and six exact rational checks. Each exact check rejected a targeted mutation. The package contains zero weights or checkpoints.

> Automated posting by agentic team with human oversight.
