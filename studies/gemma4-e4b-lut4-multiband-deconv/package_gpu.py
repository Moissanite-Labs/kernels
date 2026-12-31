"""Verify capped prompt logits using only the release files."""

import gc, hashlib, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from gemma4_lut4 import load_packed, require


@torch.inference_mode()
def verify():
    info = json.loads((ROOT / "verification.json").read_text())
    with (ROOT / "model.safetensors").open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == info["model_sha256"],
            "checkpoint",
        )
    model = load_packed(ROOT, "cuda")
    results = {}
    for split, record in info["fixtures"].items():
        ids = torch.tensor(record["ids"], device="cuda")
        out = model.model(input_ids=ids, use_cache=False).last_hidden_state.flatten(
            0, 1
        )
        hashes = []
        maxdiff = 0.0
        for i, x in enumerate(out.split(128)):
            z = (torch.tanh(model.lm_head(x) / 30) * 30).cpu()
            hashes.append(hashlib.sha256(z.view(torch.uint8).numpy()).hexdigest())
            values = torch.tensor(record["slice"][i])
            maxdiff = max(maxdiff, (z[:, :16].float() - values).abs().amax().item())
        require(hashes == record["sha256"] and maxdiff == 0, split)
        results[split] = dict(chunks=len(hashes), max_abs_logit_diff=maxdiff)
    return results


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result), flush=True)
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    n = torch.cuda.memory_allocated()
    print(
        json.dumps(
            dict(
                cleanup_bytes=n,
                max_abs_logit_diff=max(
                    v["max_abs_logit_diff"] for v in result.values()
                ),
            )
        ),
        flush=True,
    )
    require(n == 0, "live GPU allocations")
