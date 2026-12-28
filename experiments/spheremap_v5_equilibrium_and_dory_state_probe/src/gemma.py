"""One decoder layer resident at a time. Use the actual text tower and tied head."""

import json
import math

import torch
import torch.nn.functional as F
from data import check, digest, save, snapshot, wiki
from quant import Codec
from safetensors import safe_open
from search import adaptive, expanded, row_pack
from tokenizers import Tokenizer
from tomography import calibrate, measure, scales, sensitivity
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextConfig,
    Gemma4TextModel,
    Gemma4TextRotaryEmbedding,
)


def stream(model, state, arm, words, ple, rms, alpha=0.0, cache=None):
    cache = {} if cache is None else cache
    rows = []
    codec = Codec("nf4")
    collect = arm == "bf16" and len(words) == 1

    def stage(layer, args):
        i = layer.self_attn.layer_idx
        local = {}
        j = 0
        for key in sorted(layer.state_dict()):
            name = f"layers.{i}.{key}"
            w = state[name].cuda()
            if key.endswith("_proj.weight"):
                seed = 20261227 + 23 * i + j
                j += 1
                if collect:

                    def record(mod, x, name=name):
                        rms[name] = x[0].float().flatten(0, -2).square().mean(0).sqrt()

                    handles.append(
                        layer.get_submodule(key[:-7]).register_forward_pre_hook(record)
                    )
                if arm != "bf16":
                    normal = arm.startswith("nf4")
                    row = arm.endswith("row")
                    if name not in cache:
                        r = rms[name]
                        if normal:
                            parts = (
                                row_pack(w, codec.tab, True) if row else codec.pack(w)
                            )
                        else:
                            parts = adaptive(w, seed, scales(r, alpha), row)
                        cache[name] = tuple(v.cpu() for v in parts)
                    parts = tuple(v.cuda() for v in cache[name])
                    if normal:
                        q, g = parts
                        z = codec.unpack(
                            q, g.expand(-1, w.shape[1] // 64).contiguous()
                        ).bfloat16()
                    else:
                        z = expanded(parts, w.dtype)
                    if len(words) == 1:
                        rows.append(sensitivity(w, z, rms[name]))
                    if arm.endswith("_repair"):
                        r = rms[name]
                        idx = r.topk(math.ceil(len(r) * 0.01)).indices
                        z[:, idx] = w[:, idx]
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
    if arm != "bf16":
        check(len(cache) == 205, "projection count")
    if collect:
        check(len(rms) == 205, "activation count")
    return torch.cat(hidden), cache, rows


def run(s, mode):
    check(mode == "text", "Gemma mode")
    root = snapshot("gemma")
    cfg = Gemma4TextConfig(
        **json.loads((root / "config.json").read_text())["text_config"]
    )
    cfg._attn_implementation = "sdpa"
    text, sha = wiki("test")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    labels = torch.tensor(
        tok.encode(text, add_special_tokens=False).ids[: 32 * 512]
    ).view(32, 512)
    val, vsha = wiki("validation")
    vy = torch.tensor(tok.encode(val, add_special_tokens=False).ids[:512])[None]
    x = F.pad(torch.cat([vy, labels])[:, :-1], (1, 0), value=cfg.bos_token_id)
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
        stats.update(
            validation_sha=vsha, validation_ids=digest(vy.numpy().tobytes()), choices={}
        )
        rms = {}
        s.tokens = 0

        def score(h, y):
            tied = weight.cuda()

            def head(a):
                return (
                    torch.tanh(F.linear(a, tied) / cfg.final_logit_softcapping)
                    * cfg.final_logit_softcapping
                ).float()

            if len(y) == 1:
                return calibrate(head, h, y)
            return measure(head, h, ref, y, cal)

        for arm in (
            "bf16",
            "nf4",
            "nf4_repair",
            "nf4_row",
            "v4",
            "v4_repair",
            "v4_row",
            "v5",
            "v5_row",
        ):
            best = None
            for alpha in [0.25, 0.50] if arm.startswith("v5") else [0.0]:
                vh, cache, diag = stream(
                    model, state, arm, words[:1], ple[:1], rms, alpha
                )
                cal = score(vh, vy)
                s.tokens += 512
                stats["choices"].setdefault(arm, []).append(
                    [alpha, cal["validation_nll"]]
                )
                if best is None or cal["validation_nll"] < best[0]:
                    best = (cal["validation_nll"], alpha, cache, diag, cal)
            _, alpha, cache, diag, cal = best
            del best
            torch.cuda.empty_cache()
            h, _, _ = stream(model, state, arm, words[1:], ple[1:], rms, alpha, cache)
            if arm == "bf16":
                ref = h
            row = score(h, labels)
            row["alpha"] = alpha
            row["bpw"] = 16
            if cache:
                bits = sum(
                    t.numel() * t.element_size() * 8
                    for parts in cache.values()
                    for t in parts
                )
                if arm.startswith("nf4"):
                    bits += 16 * 32
                row["projection_weights"] = sum(state[k].numel() for k in cache)
                row["bpw"] = bits / row["projection_weights"]
                check(row["bpw"] <= 4.35, "budget")
                row["sensitivity"] = torch.stack(diag).double().sum(0).tolist()
            if arm.endswith("_repair"):
                row.pop("bpw")
                stats.setdefault("repair", {})[arm[:-7]] = row
            else:
                stats["arms"][arm] = row
            s.tokens += labels.numel()
            print(arm, alpha, row["ppl"], row["kl"], flush=True)
            save("gemma.json", stats)
            del cache
            torch.cuda.empty_cache()
