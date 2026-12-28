import gc
import math

import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from common import Args, R, check, device, library, torch
from data import digest, save, snapshot, timed, wiki
from quant import Codec
from search import encode, protect


def corpus(root):
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = tok.encode((R / "eval_corpus.txt").read_text(), add_special_tokens=False).ids
    check(len(ids) >= 4097, "short corpus")
    return device(ids)


def size(x):
    return x.numel() * x.element_size()


def norm(h, w):
    t = h.float()
    return w * (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1.0e-6)).half()


class Decoder:
    def __init__(self, root, kind):
        self.w = {}
        self.kind = kind
        self.launch = library().launch
        self.direct = library().w8
        self.errors = {}
        self.seeds = {}
        self.total = 0
        self.extra = 0
        if kind != "fp16":
            self.codec = Codec("nf4" if kind == "v4" else kind)
            self.mode = {"adaptive": 3, "nf4": 5, "v4": 7}[kind]
            self.work = torch.empty((2, 16, 8960), device="cuda")
        self.count = self.stored = 0
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as f:
            for i in range(28):
                keys = sorted(
                    k
                    for k in f.keys()
                    if k.startswith(f"model.layers.{i}.") and k.endswith("_proj.weight")
                )
                for j, key in enumerate(keys):
                    self.seeds[key] = 20261227 + 23 * i + j
            for name in f.keys():
                t = f.get_tensor(name).to("cuda", dtype=torch.float16)
                if name.endswith("_proj.weight"):
                    self.count += 1
                    self.total += t.numel()
                    if kind == "v4":
                        t, self.errors[name] = encode(t, self.seeds[name])
                    elif kind != "fp16":
                        t = self.codec.pack(t)
                self.w[name] = t
                self.stored += sum(map(size, t)) if isinstance(t, tuple) else size(t)
        check(self.count == 196, "projection count")
        self.embed = self.w["model.embed_tokens.weight"]
        self.book_bytes = (
            0
            if kind in ("fp16", "v4")
            else size(self.codec.tab) + sum(map(size, self.codec.signs.values()))
        )
        self.positions = torch.arange(1024, device="cuda")
        freq = 1.0 / (1.0e6 ** (torch.arange(64, device="cuda").float() / 64))
        phase = (self.positions[:, None] * freq).repeat(1, 2)
        self.cos = phase.cos().half()
        self.sin = phase.sin().half()

    def aux_bits(self):
        return sum(
            8 * size(t) for w in self.w.values() if isinstance(w, tuple) for t in w[2:]
        )

    def proj(self, x, key):
        w = self.w[key + ".weight"]
        bias = self.w.get(key + ".bias")
        if self.kind == "fp16":
            return F.linear(x, w, bias)
        data, meta = w[:2]
        n, k = data.shape[0], x.shape[-1]
        src = x.reshape(-1, k).contiguous()
        out = torch.empty((len(src), n), device="cuda")
        sign = self.codec.sign(k)
        stream = torch.cuda.current_stream().cuda_stream
        table = self.codec.tab
        if self.kind == "v4" and data.dtype != torch.int8:
            sign, table = w[2:]
        if data.dtype == torch.int8:
            check(
                self.direct(
                    *(a.data_ptr() for a in (src, data, meta, out)),
                    len(src),
                    n,
                    k,
                    stream,
                )
                == 0,
                "w8",
            )
        else:
            for i in range(0, len(src), 16):
                args = Args(
                    *(
                        a.data_ptr()
                        for a in (data, meta, src[i:], sign, table, self.work, out[i:])
                    ),
                    n,
                    k,
                )
                check(
                    self.launch(args, min(16, len(src) - i), self.mode, stream) == 0,
                    "projection",
                )
        if bias is not None:
            out.add_(bias)
        return out.half().view(*x.shape[:-1], n)

    def head(self, h):
        return F.linear(norm(h, self.w["model.norm.weight"]), self.embed)

    def hidden(self, ids, cache=None, pos=None):
        b, t = ids.shape
        h = F.embedding(ids, self.embed)
        idx = self.positions[:t] if pos is None else pos
        co = self.cos.index_select(0, idx)
        si = self.sin.index_select(0, idx)
        mask = (
            None
            if pos is None
            else (self.positions[: cache.size(-2)] <= pos)[None, None, None, :]
        )

        def rope(x):
            a, z = x.chunk(2, -1)
            return x * co + torch.cat((-z, a), -1) * si

        for i in range(28):
            p = f"model.layers.{i}."
            x = norm(h, self.w[p + "input_layernorm.weight"])
            q, k, v = [
                self.proj(x, p + "self_attn." + r + "_proj")
                .view(b, t, -1, 128)
                .transpose(1, 2)
                for r in "qkv"
            ]
            q, k = rope(q), rope(k)
            if cache is not None:
                ck, cv = cache[i].unbind(0)
                if pos is None:
                    ck[:, :, :t].copy_(k)
                    cv[:, :, :t].copy_(v)
                else:
                    ck.index_copy_(2, pos, k)
                    cv.index_copy_(2, pos, v)
                    k, v = ck, cv
            a = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=pos is None, enable_gqa=True
            )
            a = a.transpose(1, 2).reshape(b, t, -1)
            o = self.proj(a, p + "self_attn.o_proj")
            h = h + o
            x = norm(h, self.w[p + "post_attention_layernorm.weight"])
            g = self.proj(x, p + "mlp.gate_proj")
            u = self.proj(x, p + "mlp.up_proj")
            x = F.silu(g) * u
            y = self.proj(x, p + "mlp.down_proj")
            h = h + y

        return h


def contexts(net, ids):
    return torch.cat(
        [net.hidden(ids[i : i + 512][None])[0] for i in range(0, 4096, 512)]
    )


def quality(net, ids, base, h):
    totals = torch.zeros(5, dtype=torch.double, device="cuda")
    chunks = []
    for i in range(0, 4096, 64):
        y = ids[i + 1 : i + 65, None]
        a = net.head(base[i : i + 64]).double().log_softmax(-1)
        z = net.head(h[i : i + 64]).double().log_softmax(-1)
        p, q = a.topk(5).indices, z.topk(5).indices
        block = torch.stack(
            (
                -z.gather(1, y).sum(),
                (a.exp() * (a - z)).sum(),
                (p[:, 0] == q[:, 0]).sum(),
                (p[:, :, None] == q[:, None, :]).sum() / 5.0,
                (p[:, 0:1] == q).sum(),
            )
        )
        chunks.append(block)
        totals += block
    loss, kl, one, five, hit = (totals / 4096).tolist()
    return dict(
        chunk_sums=torch.stack(chunks).tolist(),
        tokens=4096,
        ppl=math.exp(loss),
        nll=loss,
        kl=kl,
        top1=100 * one,
        top5_overlap=100 * five,
        teacher_in_top5=100 * hit,
        weight_bytes=net.stored,
        auxiliary_bytes=net.book_bytes,
        packed_layers=0 if net.kind == "fp16" else net.count,
    )


def rank(net, root, x, p):
    def divergence():
        z = net.head(net.hidden(x)[0]).float().log_softmax(-1)
        return (p.exp() * (p - z)).sum(-1, dtype=torch.double).mean().item()

    ctrl = divergence()
    rows = {}
    with safe_open(root / "model.safetensors", framework="pt") as f:
        for name in net.seeds:
            old = net.w[name]
            w = f.get_tensor(name).cuda().half().float()
            net.w[name] = protect(w)
            kl = divergence()
            net.w[name] = old
            rows[name] = dict(
                kl=kl,
                gain=ctrl - kl,
                weights=w.numel(),
                gain_per_byte=2 * (ctrl - kl) / w.numel(),
            )
            if len(rows) % 28 == 0:
                print("validation", len(rows))
        extra = 0
        pins = []
        for key in sorted(rows, key=lambda k: -rows[k]["gain_per_byte"]):
            row = rows[key]
            # Include the runtime signs and FP32 tables for an upper bound.
            cost = 4 * row["weights"]
            if row["gain"] > 0 and (extra + cost + net.aux_bits()) <= 0.10 * net.total:
                extra += cost
                pins.append(key)
    check(pins and len(rows) == 196, "ranking incomplete")
    return dict(
        control=ctrl, interventions=rows, pins=pins, validation_tokens=x.numel()
    )


def pin(net, root, pins):
    with safe_open(root / "model.safetensors", framework="pt") as f:
        for name in pins:
            old = net.w[name]
            w = f.get_tensor(name).cuda().half().float()
            net.w[name] = protect(w)
            net.extra += 4 * w.numel()
            net.stored += sum(map(size, net.w[name])) - sum(map(size, old))


def bench(net, ids, s):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cache = torch.zeros((28, 2, 1, 2, 192, 128), device="cuda", dtype=torch.half)
        net.hidden(ids[:127][None], cache)
        pos = device([127])
        token = ids[127:128].reshape(1, 1).clone()
        result = torch.empty((64, 1, 1), device="cuda", dtype=torch.long)

        def step():
            token.copy_(net.head(net.hidden(token, cache, pos)).argmax(-1))
            pos.add_(1)

        def reset():
            token.copy_(ids[127:128].reshape(1, 1))
            pos.fill_(127)
            cache[:, :, :, :, 127:].zero_()

        for _ in range(5):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()

        def generate(fn):
            for dst in result.unbind(0):
                fn()
                dst.copy_(token)

        reset()
        generate(step)
        gold = result.clone()
        runs = []
        for _ in range(5):
            reset()
            row = timed(s, 64, lambda: generate(graph.replay))
            check(torch.equal(result, gold), "graph parity")
            row["sha"] = digest(result.cpu().numpy().tobytes())
            runs.append(row)
    stream.synchronize()
    return runs


def run(s, mode):
    check(mode == "all", "benchmark")
    root = snapshot("Qwen--Qwen2.5-1.5B-Instruct")
    ids = corpus(root)
    val, sha = wiki("validation")
    val = device(
        Tokenizer.from_file(str(root / "tokenizer.json"))
        .encode(val, add_special_tokens=False)
        .ids[:128]
    )[None]
    net = Decoder(root, "fp16")
    base = contexts(net, ids)
    p = net.head(net.hidden(val)[0]).float().log_softmax(-1)
    stats = dict(
        validation_sha=sha,
        revision=root.name,
        eval_sha=digest(ids[:4097].cpu().numpy().tobytes()),
        arms={},
    )
    for arm in ("fp16", "adaptive", "nf4", "v4", "protected"):
        if arm == "protected":
            pin(net, root, stats["ranking"]["pins"])
        elif arm != "fp16":
            del net
            gc.collect()
            torch.cuda.empty_cache()
            net = Decoder(root, arm)
        if arm == "v4":
            stats["scale_sse"] = net.errors
            stats["ranking"] = rank(net, root, val, p)
        h = base if arm == "fp16" else contexts(net, ids)
        q = quality(net, ids, base, h)
        s.tokens = getattr(s, "tokens", 0) + 4096
        q.update(
            projection_count=net.count,
            projection_weights=net.total,
            bpw=16 if arm == "fp16" else 4.25 + net.extra / net.total,
            runtime_metadata_bits=net.aux_bits() + net.book_bytes * 8,
        )
        print(arm, q["ppl"], q["kl"], q["top1"], q["top5_overlap"])
        q["decode"] = bench(net, ids, s)
        stats["arms"][arm] = q
        save("qwen.json", stats)
        del h
