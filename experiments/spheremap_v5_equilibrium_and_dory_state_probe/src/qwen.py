import gc
import math
from pathlib import Path

import torch.nn.functional as F
from common import Args, check, device, library, torch
from data import digest, save, snapshot, timed, wiki
from quant import Codec
from safetensors import safe_open
from search import adaptive, expanded, row_pack
from tokenizers import Tokenizer
from tomography import calibrate, measure, scales, sensitivity


def corpus(root):
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = tok.encode(
        Path(__file__).with_name("eval_corpus.txt").read_text(),
        add_special_tokens=False,
    ).ids
    check(len(ids) >= 4097, "short corpus")
    return device(ids)


def size(x):
    return x.numel() * x.element_size()


def norm(h, w):
    t = h.float()
    return w * (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1.0e-6)).half()


class Decoder:
    def __init__(self, root, kind, rms, alpha=0.0):
        self.rms = rms
        self.capture = False
        self.diagnostics = []
        self.repair = {}
        self.w = {}
        self.kind = kind
        self.launch = library().launch

        self.seeds = {}
        self.total = 0

        if kind != "fp16":
            self.codec = Codec("adaptive" if kind == "adaptive" else "nf4")
            self.mode = 3 if kind == "adaptive" else 5 if kind.startswith("nf4") else 7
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
                    if kind != "fp16":
                        r = rms[name]
                        row = kind.endswith("row")
                        if self.mode == 7:
                            parts = adaptive(t, self.seeds[name], scales(r, alpha), row)
                            dense = expanded(parts, torch.float32)
                        else:
                            parts = (
                                row_pack(t, self.codec.tab, True)
                                if row
                                else self.codec.pack(t)
                            )
                            q, scale = parts
                            dense = self.codec.unpack(
                                q, scale.expand(-1, t.shape[1] // 64).contiguous()
                            )
                        self.diagnostics.append(sensitivity(t, dense, r))
                        if kind in ("nf4", "adaptive", "v4", "v5"):
                            ix = r.topk(math.ceil(len(r) * 0.01)).indices
                            self.repair[name] = (
                                ix,
                                (t[:, ix] - dense[:, ix]).contiguous(),
                            )
                        t = parts
                self.w[name] = t
                self.stored += sum(map(size, t)) if isinstance(t, tuple) else size(t)
        check(self.count == 196, "projection count")
        self.embed = self.w["model.embed_tokens.weight"]
        self.book_bytes = (
            0
            if kind == "fp16" or self.mode == 7
            else size(self.codec.tab) + sum(map(size, self.codec.signs.values()))
        )
        self.positions = torch.arange(1024, device="cuda")
        freq = 1.0 / (1.0e6 ** (torch.arange(64, device="cuda").float() / 64))
        phase = (self.positions[:, None] * freq).repeat(1, 2)
        self.cos = phase.cos().half()
        self.sin = phase.sin().half()

    def proj(self, x, key):
        w = self.w[key + ".weight"]
        bias = self.w.get(key + ".bias")
        if self.capture:
            self.rms[key + ".weight"] = x.float().flatten(0, -2).square().mean(0).sqrt()
        if self.kind == "fp16":
            return F.linear(x, w, bias)
        data, meta = w[:2]
        n, k = data.shape[0], x.shape[-1]
        src = x.reshape(-1, k).contiguous()
        out = torch.empty((len(src), n), device="cuda")
        stream = torch.cuda.current_stream().cuda_stream
        sign, table = w[2:] if self.mode == 7 else (self.codec.sign(k), self.codec.tab)
        for i in range(0, len(src), 16):
            args = Args(
                *(
                    a.data_ptr()
                    for a in (data, meta, src[i:], sign, table, self.work, out[i:])
                ),
                n,
                k,
                int(meta.size(1) == 1),
            )
            check(
                self.launch(args, min(16, len(src) - i), self.mode, stream) == 0,
                "projection",
            )
        if self.repair:
            idx, residual = self.repair[key + ".weight"]
            out.add_(F.linear(src.index_select(1, idx).float(), residual))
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


def bench(net, ids, s, first):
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

        for _ in range(1):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()

        def generate(fn):
            for dst in result.unbind(0):
                fn()
                dst.copy_(token)

        reset()
        generate(step if first else graph.replay)
        gold = result.clone()
        runs = []
        for _ in range(1):
            reset()
            row = timed(s, 64, lambda: generate(graph.replay))
            check(torch.equal(result, gold), "graph parity")
            row["sha"] = digest(result.cpu().numpy().tobytes())
            runs.append(row)
    stream.synchronize()
    return runs[0]


def move(net, where):
    for name, w in net.w.items():
        if name.endswith("_proj.weight"):
            net.w[name] = tuple(a.to(where) for a in w)
    torch.cuda.empty_cache()


def run(s, mode):
    check(mode == "all", "mode")
    root = snapshot("qwen")
    ids = corpus(root)
    text, sha = wiki("validation")
    val = device(
        Tokenizer.from_file(str(root / "tokenizer.json"))
        .encode(text, add_special_tokens=False)
        .ids[:513]
    )
    stats = dict(
        revision=root.name,
        eval_sha=digest(ids[:4097].cpu().numpy().tobytes()),
        validation_sha=sha,
        validation_ids=digest(val.cpu().numpy().tobytes()),
        arms={},
        choices={},
    )
    rms = {}
    teacher = Decoder(root, "fp16", rms)
    teacher.capture = True
    vh = teacher.hidden(val[:-1][None])[0]
    teacher.capture = False
    ref = contexts(teacher, ids)
    cal = calibrate(teacher.head, vh, val[1:])
    stats["arms"]["fp16"] = dict(
        **measure(teacher.head, ref, ref, ids[1:4097], cal), bpw=16, decode=[]
    )
    s.tokens = 4608
    del teacher
    torch.cuda.empty_cache()
    packed = {}
    for arm in ("nf4", "adaptive", "v4", "nf4_row", "v4_row", "v5", "v5_row"):
        best = None
        for alpha in [0.25, 0.50] if arm.startswith("v5") else [0.0]:
            net = Decoder(root, arm, rms, alpha)
            repair = net.repair
            net.repair = {}
            h = net.hidden(val[:-1][None])[0]
            cal = calibrate(net.head, h, val[1:])
            s.tokens += 512
            stats["choices"].setdefault(arm, []).append([alpha, cal["validation_nll"]])
            if best is None or cal["validation_nll"] < best[0]:
                best = (cal["validation_nll"], alpha, net, cal, repair)
            del net
        _, alpha, net, cal, repair = best
        del best
        h = contexts(net, ids)
        bits = (
            sum(8 * size(t) for w in net.w.values() if isinstance(w, tuple) for t in w)
            + 8 * net.book_bytes
        )
        row = stats["arms"][arm] = dict(
            **measure(net.head, h, ref, ids[1:4097], cal),
            alpha=alpha,
            bpw=bits / net.total,
            projection_weights=net.total,
            sensitivity=torch.stack(net.diagnostics).double().sum(0).tolist(),
            decode=[],
        )
        check(row["bpw"] <= 4.35, "budget")
        print(arm, alpha, row["ppl"], row["kl"], row["bpw"], flush=True)
        s.tokens += 4096
        if repair:
            net.repair = repair
            cal = calibrate(net.head, net.hidden(val[:-1][None])[0], val[1:])
            stats.setdefault("repair", {})[arm] = measure(
                net.head, contexts(net, ids), ref, ids[1:4097], cal
            )
            net.repair = {}
            s.tokens += 4608
        save("qwen.json", stats)
        if arm in ("nf4", "adaptive", "v4", "v5", "v5_row"):
            move(net, "cpu")
            if packed:
                shared = packed["nf4"]
                for key in net.w:
                    if not key.endswith("_proj.weight"):
                        net.w[key] = shared.w[key]
                net.embed = shared.embed
            packed[arm] = net
        del net, repair
        gc.collect()
        torch.cuda.empty_cache()
    names = ["fp16", *packed]
    for i in range(5):
        for arm in names[i:] + names[:i]:
            if arm == "fp16":
                net = Decoder(root, arm, rms)
            else:
                net = packed[arm]
                move(net, "cuda")
            result = bench(net, ids, s, i == 0)
            print(i, arm, result["tps"], flush=True)
            stats["arms"][arm]["decode"].append(result)
            if arm != "fp16":
                move(net, "cpu")
            del net
            gc.collect()
            torch.cuda.empty_cache()
        save("qwen.json", stats)
