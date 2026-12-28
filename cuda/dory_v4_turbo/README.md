# Dory 2.0 4B SphereMap v4-Turbo

This CUDA engine runs one greedy Dory reply at a time. It reads the existing SphereMap v4 LUT4 checkpoint. The engine contains no weights.

Turbo rotates each input once before the row loop. The CUDA kernel then reads pairs of four-bit codes and accumulates their products in the same order as the v4 reference. CUDA graphs replay the four recurrent passes.

Suffix-PLD looks for the longest matching suffix of four to twelve tokens in the prompt. The CPU proposes seven tokens from the most recent match. Dory checks all seven and supplies the next token. On a disagreement it emits its own correction, restores the recurrent state and clears later attention slots.

## Run locally

Use Linux, Python 3.12, a CUDA build of PyTorch and an NVIDIA toolkit with `nvcc` on your path. The CLI builds in a temporary directory. Keep the full [checkpoint](https://huggingface.co/ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4) outside your source tree. The engine checks the hashes of the weights, tokenizer, configuration and Python loader before importing the model.

```bash
sha256sum -c SHA256SUMS
python3 -m pip install -r requirements.txt
model="$HOME/hf-releases/Dory-2.0-4B-SphereMap-v4-LUT4"
hf download ahrazzle/Dory-2.0-4B-SphereMap-v4-LUT4 --local-dir "$model"
(cd "$model" && sha256sum -c SHA256SUMS)
python3 -I -B generate_v4_turbo.py --model-dir "$model" --mode turbo \
  --prompt "Explain the two indices of a ring buffer." --max-new-tokens 128
python3 -I -B generate_v4_turbo.py --model-dir "$model" --mode suffix-pld \
  --prompt "Copy exactly: a red door, a green roof, a blue window and a brass key." \
  --max-new-tokens 64 --verify-parity
```

The draft needs zero GPU memory. The width-eight verifier saves 410.48 MiB of state in addition to the graphs. Code edits often reuse long spans. On original prose a miss costs a lookup and a misleading match can cost a full verification.

## Check the implementation

```bash
CUDA_VISIBLE_DEVICES="" python3 -I -B test_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -O -B test_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B -W error test_cpu.py
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python3 -I -B verify_gpu.py --model-dir "$model"
```

The CPU tests cover lookup, every rejection position, token comparison, power integration, imports and CLI help. The GPU test compares full logits and checks both token IDs and cache bytes after a code edit and a ring buffer explanation. It needs NVML and an idle GPU at index zero.

The build detects the device, accepts `CUDA_ARCH=89` for cross-compilation and falls back to `sm_86`. We tested an RTX 3080 Laptop GPU. The BF16 adapter kernels reproduce the scalar reductions on that setup. Check parity again when changing the GPU or the maths libraries. The checkpoint carries its own licence and notices.
