"""All-target teacher forcing with a parallel causal block-mass screen."""

import sys
import json
import hashlib
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers import Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safe_run import run

ROOT = Path("../replays")
EPS = [0.0001, 0.001, 0.005, 0.01]


def load(size):
    hub = Path.home() / ".cache/huggingface/hub"
    snap = next((hub / f"models--Qwen--Qwen2.5-{size}" / "snapshots").iterdir())
    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    data = next(hub.glob("datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test*.parquet"))
    ids = tok.encode("\n".join(pq.read_table(data)["text"].to_pylist()), add_special_tokens=False).ids
    model = (
        Qwen2ForCausalLM.from_pretrained(
            str(snap), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    return model, torch.tensor([[model.config.bos_token_id] + ids], device="cuda")


def qkv(layer, x, rope):
    a = layer.self_attn
    z = layer.input_layernorm(x)
    q, k, v = [
        proj(z).view(1, z.size(1), -1, a.head_dim).transpose(1, 2)
        for proj in (a.q_proj, a.k_proj, a.v_proj)
    ]
    q, k = apply_rotary_pos_emb(q, k, *rope)
    return q, k, v


def finish(layer, x, attn):
    x = x + layer.self_attn.o_proj(attn.transpose(1, 2).reshape_as(x))
    # Bound the MLP workspace on long prefixes.
    for y in x.split(1024, dim=1):
        y.add_(layer.mlp(layer.post_attention_layernorm(y)))
    return x


def sdpa(q, k, v, causal=False):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)


@triton.jit
def _causal(
    Q,
    K,
    V,
    Norm,
    Out,
    Count,
    Eps,
    T: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    h = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    d = tl.arange(0, D)
    ix = (h * T + row[:, None]) * D + d[None, :]
    q = tl.load(Q + ix, row[:, None] < T, 0.0)
    sc: tl.constexpr = D**-0.5
    norm = (
        tl.sqrt(tl.sum(q.to(tl.float32) * q.to(tl.float32), 1))
        * tl.load(Norm + (h // G) * T + row, row < T, 0.0)
        * sc
    )
    # Relative to full mass. Each eligible block spends an equal quota.
    quota = (
        Eps
        / (1.0 + Eps)
        / tl.maximum(1, (row + 1 - 128) // 16 - 1)
        * tl.exp(-0.0001 * (1 + norm))
        * 0.998
    )
    peak = tl.full((R,), -float("inf"), tl.float32)
    full = tl.full((R,), 0.0, tl.float32)
    kept = tl.full((R,), 0.0, tl.float32)
    count = tl.full((R,), 0, tl.int32)
    acc = tl.full((R, D), 0.0, tl.float32)
    for start in range(0, (tl.program_id(0) + 1) * R, C):
        col = start + tl.arange(0, C)
        off = ((h // G) * T + col[:, None]) * D + d[None, :]
        k = tl.load(K + off, col[:, None] < T, 0.0)
        v = tl.load(V + off, col[:, None] < T, 0.0)
        a = tl.dot(q, tl.trans(k)) * sc
        a = tl.where(row[:, None] >= col[None, :], a, -float("inf"))
        hi = tl.maximum(peak, tl.max(a, 1))
        alpha = tl.exp(peak - hi)
        w = tl.exp(a - hi[:, None])
        full = full * alpha + tl.sum(w, 1)
        blocks = tl.reshape(w, (R, C // 16, 16))
        j = start // 16 + tl.arange(0, C // 16)
        skip = (
            (j[None, :] > 0)
            & ((j[None, :] + 1) * 16 <= row[:, None] + 1 - 128)
            & (tl.sum(blocks, 2) < (quota * full)[:, None])
        )
        count += tl.sum(skip.to(tl.int32), 1)
        rem = tl.reshape(tl.where(skip[:, :, None], 0.0, blocks), (R, C))
        kept = kept * alpha + tl.sum(rem, 1)
        acc = tl.dot(rem.to(v.dtype), v, acc * alpha[:, None])
        peak = hi
    tl.store(Out + ix, acc / kept[:, None], row[:, None] < T)
    tl.store(Count + h * T + row, count, row < T)


def causal(q, k, v, eps):
    q, k, v = [x.contiguous() for x in (q, k, v)]
    _, h, t, d = q.shape
    out = torch.empty_like(q)
    counts = torch.empty((h, t), device=q.device, dtype=torch.int32)
    norms = k.float().norm(dim=-1).cummax(dim=-1).values
    _causal[(triton.cdiv(t, 64), h)](
        q, k, v, norms, out, counts, eps, t, h, h // k.size(1), d, 64, 64, num_warps=4, num_stages=2
    )
    return out, counts


def score(model, tokens, eps):
    net = model.model
    t = tokens.size(1) - 1
    x = net.embed_tokens(tokens[:, :t])
    rope = net.rotary_emb(x, torch.arange(t, device="cuda")[None, :])
    stats = []
    for layer in net.layers:
        q, k, v = qkv(layer, x, rope)
        ref = sdpa(q, k, v, True)
        if eps is None:
            out = ref
        else:
            out, counts = causal(q, k, v, eps)
            a, b = [z.transpose(1, 2).reshape(t, -1).float() for z in (ref, out)]
            stats.append(
                torch.stack(
                    [
                        ((a - b).norm(dim=1) / a.norm(dim=1)).sum(),
                        F.cosine_similarity(a, b).sum(),
                        counts.sum(),
                    ]
                )
            )
        x = finish(layer, x, out)
    return net.norm(x)[0], torch.stack(stats).double().sum(0) if stats else None


def metrics(model, base, y, targets):
    # Small chunks keep the 3B model and logits resident together.
    vals = []
    for a, b, z in zip(base.split(256), y.split(256), targets.split(256)):
        ref = model.lm_head(a).float()
        test = model.lm_head(b).float()
        p, r = ref.log_softmax(-1), test.log_softmax(-1)
        vals.append(
            torch.stack(
                [
                    F.nll_loss(p, z, reduction="sum"),
                    F.nll_loss(r, z, reduction="sum"),
                    (p.exp() * (p - r)).sum(),
                    (p.argmax(1) == r.argmax(1)).sum(),
                    (ref - test).abs().max(),
                ]
            )
        )
    stats = torch.stack(vals).double()
    return torch.cat([stats[:, :4].sum(0), stats[:, 4].max().view(1)])


def sweep(size, span):
    model, ids = load(size)
    n = ids.size(1) - 1
    digest = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    path = ROOT / f"corpus-{size}-{span}.json"
    state = json.loads(path.read_text()) if path.exists() else []
    h, l = model.config.num_attention_heads, model.config.num_hidden_layers
    start = time.monotonic()
    for i in range(len(state) * span, n, span):
        tokens = ids[:, i : i + span + 1]
        t = tokens.size(1) - 1
        base, _ = score(model, tokens, None)
        batch = []
        for eps in [0.0] + EPS:
            test, stat = score(model, tokens, eps)
            a, b, kl, hits, err = metrics(model, base, test, tokens[0, 1:]).tolist()
            rel, cos, drop = stat.tolist()
            batch.append(
                dict(
                    model=size,
                    span=span,
                    first_target=i + 1,
                    targets=t,
                    eps=eps,
                    token_sha256=digest,
                    base_nll=a,
                    nll=b,
                    kl_sum=kl,
                    hits=int(hits),
                    max_logit_delta=err,
                    rel_sum=rel,
                    cos_sum=cos,
                    layer_tokens=l * t,
                    drops=int(drop),
                    blocks=h * l * sum((j + 15) // 16 for j in range(1, t + 1)),
                )
            )
        state.append(batch)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(path)
        if len(state) % 5 == 1:
            print(
                size,
                len(state),
                n,
                round(time.monotonic() - start, 2),
                batch[-1]["kl_sum"] / t,
                100 * drop / batch[-1]["blocks"],
                torch.cuda.max_memory_allocated() // 2**20,
            )


if __name__ == "__main__":
    run(lambda: sweep(sys.argv[1], int(sys.argv[2])))
