"""One decoder layer resident at a time. Use the actual text tower and tied head."""

import json
import math

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextConfig,
    Gemma4TextModel,
    Gemma4TextRotaryEmbedding,
)

from data import check, digest, save, snapshot, wiki
from quant import Codec
from search import _expand, encode


def decoded(parts, w):
    q, s, d, lut = (a.cuda() for a in parts)
    out = torch.empty_like(w)
    _expand[(s.numel() // 8,)](q, s, d, lut, out, w.shape[1], False, True)
    return out


def stream(model, state, arm, words, ple):
    cache = {}
    rows = {}
    codec = Codec("nf4")

    def stage(layer, args):
        i = layer.self_attn.layer_idx
        local = {}
        j = 0
        for key in sorted(layer.state_dict()):
            name = f"layers.{i}.{key}"
            w = state[name].cuda()
            if arm != "bf16" and key.endswith("_proj.weight"):
                seed = 20261227 + 23 * i + j
                j += 1
                if name not in cache:
                    if arm == "nf4":
                        parts = codec.pack(w)
                        errors = None
                    else:
                        parts, errors = encode(w, seed, arm)
                    cache[name] = tuple(t.cpu() for t in parts)
                if arm == "nf4":
                    z = codec.unpack(*(t.cuda() for t in cache[name])).bfloat16()
                else:
                    z = decoded(cache[name], w)
                if name not in rows:
                    rows[name] = dict(
                        numel=w.numel(),
                        rel_l2=((z.float() - w).norm() / w.float().norm()).item(),
                        scale_sse=errors,
                    )
                w = z
            local[key] = w
        layer.load_state_dict(local, assign=True, strict=True)

    def unload(layer, args, out):
        layer.to_empty(device="meta")

    handles = []
    for layer in model.layers:
        handles.extend(
            [
                layer.register_forward_pre_hook(stage),
                layer.register_forward_hook(unload),
            ]
        )
    hidden = []
    try:
        for x, v in zip(words.split(8), ple.split(8)):
            hidden.append(
                model(
                    inputs_embeds=x.cuda(), per_layer_inputs=v.cuda(), use_cache=False
                ).last_hidden_state.cpu()
            )
    finally:
        for handle in handles:
            handle.remove()
    check(len(rows) == (0 if arm == "bf16" else 205), "active projections")
    return torch.cat(hidden), rows


def quality(weight, h, ref, labels, cap):
    head = weight.cuda()

    def logits(x):
        z = F.linear(x.cuda(), head)
        return (torch.tanh(z / cap) * cap).float()

    results = []
    for a, b, y in zip(h, ref, labels):
        totals = torch.zeros(4, device="cuda", dtype=torch.double)
        for x, r, t in zip(a.split(32), b.split(32), y.split(32)):
            u = logits(r)
            z = logits(x)
            p = u.log_softmax(-1)
            q = z.log_softmax(-1)
            top = u.topk(5).indices
            other = z.topk(5).indices
            totals += torch.stack(
                (
                    -q.gather(1, t[:, None].cuda()).sum(dtype=torch.double),
                    (p.exp() * (p - q)).sum(dtype=torch.double),
                    (u.argmax(-1) == z.argmax(-1)).sum(),
                    (top[:, :, None] == other[:, None, :]).sum(),
                )
            )
        results.append(totals.tolist())
    count = labels.numel()
    nll, kl, one, five = [sum(x) / count for x in zip(*results)]
    return dict(
        tokens=count,
        ppl=math.exp(nll),
        kl=kl,
        top1=100 * one,
        top5_overlap=20 * five,
        windows=results,
    )


def run(s, mode):
    check(mode == "text", "Gemma mode")
    root = snapshot("google--gemma-4-E2B-it")
    cfg = Gemma4TextConfig(
        **json.loads((root / "config.json").read_text())["text_config"]
    )
    cfg._attn_implementation = "sdpa"
    text, sha = wiki("test")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    labels = torch.tensor(
        tok.encode(text, add_special_tokens=False).ids[: 32 * 512]
    ).view(32, 512)
    x = F.pad(labels[:, :-1], (1, 0), value=cfg.bos_token_id)
    with torch.device("meta"):
        model = Gemma4TextModel(cfg).eval()
    model.rotary_emb = Gemma4TextRotaryEmbedding(cfg).cuda()
    stats = dict(
        test_sha=sha,
        ids_sha=digest(labels.numpy().tobytes()),
        revision=root.name,
        arms={},
    )
    with safe_open(root / "model.safetensors", framework="pt") as f:
        state = {
            k: f.get_tensor("model.language_model." + k) for k in model.state_dict()
        }
        for key in ("norm", "per_layer_model_projection", "per_layer_projection_norm"):
            getattr(model, key).load_state_dict(
                {"weight": state[key + ".weight"].cuda()}, assign=True
            )
        weight = state["embed_tokens.weight"]
        words = weight[x] * torch.tensor(cfg.hidden_size**0.5, dtype=weight.dtype)
        ple = (
            state["embed_tokens_per_layer.weight"][x]
            * cfg.hidden_size_per_layer_input**0.5
        ).reshape(*x.shape, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)
        for arm in ("bf16", "nf4", "v3", "v4"):
            h, rows = stream(model, state, arm, words, ple)
            if arm == "bf16":
                ref = h
            results = quality(weight, h, ref, labels, cfg.final_logit_softcapping)
            print(
                arm,
                results["ppl"],
                results["kl"],
                torch.cuda.max_memory_allocated() / 2**20,
            )
            stats["arms"][arm] = dict(**results, projections=rows)
            s.tokens = getattr(s, "tokens", 0) + labels.numel()
            save("gemma.json", stats)
            torch.cuda.empty_cache()
