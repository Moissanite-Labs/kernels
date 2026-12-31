"""Compare short causal prefixes with the recorded full-vocabulary reference."""

import gc
import sys
import hashlib
import json
from pathlib import Path
import torch
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lut4 import load_packed, check
from test_cpu import main as integrity


@torch.no_grad()
def verify():
    integrity()
    cfg = AutoConfig.from_pretrained(
        ROOT, local_files_only=True, trust_remote_code=False
    )
    m = load_packed(cfg, ROOT / "model.safetensors").cuda()
    rec = json.loads((ROOT / "verification.json").read_text())
    for name, data in rec["fixtures"].items():
        # Preserve batch and sequence shapes. Future positions cannot affect a causal prefix.
        ids = torch.full((4, data["width"]), cfg.bos_token_id, device="cuda")
        n = len(data["ids"])
        ids[0, :n] = torch.tensor(data["ids"], device="cuda")
        h = m.model(ids, use_cache=False).last_hidden_state.flatten(0, 1)
        logits = m.lm_head(h[:128])[:n].cpu()
        digest = hashlib.sha256(logits.view(torch.uint8).numpy()).hexdigest()
        check(digest == data["sha256"] and torch.isfinite(logits).all(), name)
        diff = (
            (logits[:, :32].float() - torch.tensor(data["values"])).abs().max().item()
        )
        check(diff == 0, name)
        print(name, digest, "max_abs_logit_diff", diff)


if __name__ == "__main__":
    verify()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    live = torch.cuda.memory_allocated()
    print("cleanup_bytes", live)
    check(live == 0, "allocation")
