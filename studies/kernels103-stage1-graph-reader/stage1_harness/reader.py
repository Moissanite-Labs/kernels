"""Trainable byte reader. No access to the generator, labels or checkpoint outputs."""
from itertools import islice
from time import perf_counter_ns
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from arms_spec import ALPHABET, ARMS, BLOCK, LETTERS, budget
from causal_span_tokenizer import clauses, inputs
from graph_ledger import Event, Ledger, OPS


class Prediction(NamedTuple):
    events: tuple
    query: tuple
    answer: str = ""


def pack(lines, mode):
    return [(line, inputs(line, mode)) for line in lines]


def character_ids(word):
    return [ord(c)-96 for c in word.lower()].copy() + [0]*(LETTERS-len(word))


def tensor(rows, device):
    return torch.tensor(rows, device=device, dtype=torch.long)


def virtual(snapshot):
    """Two copy addresses per occupied slot, ordered by last successful write."""
    counts = [0, 0, 0]
    rows = []
    for a, r, b in snapshot:
        rank = counts[r]
        counts[r] += 1
        for role, word in enumerate((a, b)):
            rows.append((word, [128+role, 130+r, 133+rank] + list(word.encode("ascii"))))
    return rows


def attention(q, k, v, causal=False):
    dtype = q.dtype
    if q.is_cuda and causal:
        # Never fall back to materialising a T x T score matrix on the GPU.
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            y = F.scaled_dot_product_attention(*(x[:, None].to(torch.float16) for x in (q, k, v)),
                                                is_causal=True)
    else:
        y = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], is_causal=causal)
    return y.squeeze(1).to(dtype)


class Reader(nn.Module):
    def __init__(self, name, d):
        super().__init__()
        self.spec = ARMS[name]
        self.emb = nn.Embedding(256, d, padding_idx=0)
        self.byte = nn.GRU(d, d, batch_first=True)
        self.state = nn.GRU(d, d, batch_first=True)
        self.tap = nn.Linear(6*d, d)
        self.tags = nn.Linear(d, 6)
        self.gate = nn.Linear(d, 4)
        self.norm = nn.LayerNorm(d)
        self.out = nn.LayerNorm(d)
        width = 4*d if self.spec.mixer == "head" else 2*d
        self.ff = nn.Sequential(nn.Linear(d, width, bias=False), nn.GELU(), nn.Linear(width, d, bias=False))
        if self.spec.mixer != "head":
            self.qkv = nn.Linear(d, 3*d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
        if not self.spec.graph:
            self.spell = nn.Linear(d, LETTERS*ALPHABET)
        if sum(p.numel() for p in self.parameters()) != budget(name, d):
            raise ValueError("parameter mismatch")

    def encode(self, rows, prev=None):
        device = self.emb.weight.device
        n = len(rows)
        lengths = [len(line) for line, _ in rows]
        width = max(lengths)
        ix = torch.arange(n, device=device)
        ends = tensor(lengths, device)-1
        raw = tensor([list(s)+[0]*(width-len(s)) for s, _ in rows], device)
        x = self.emb(raw)
        if self.spec.mode != "byte":
            # Pool only over closed words. Install the side channel at the delimiter.
            spans = [(i, a, b, tag) for i, (_, words) in enumerate(rows)
                     for _, a, b, tag in words]
            if spans:
                i, a, b, t = tensor(spans, device).unbind(1)
                prefix = F.pad(x.cumsum(1), (0, 0, 1, 0))
                pooled = (prefix[i, b]-prefix[i, a])/(b-a)[:, None]
                x = x.index_put((i, b), pooled + self.emb(t), accumulate=True)
        x, _ = self.byte(x)
        if self.spec.mixer != "head":
            if self.spec.mixer == "full":
                # Compact padding before full causal attention. The only global arm.
                indices = tensor([j*width+k for j, m in enumerate(lengths) for k in range(m)], device)
                compact = x.flatten(0, 1).index_select(0, indices)[None]
                q, k, v = self.qkv(compact).chunk(3, -1)
                y = self.proj(attention(q, k, v, True)).squeeze(0)
                x = torch.index_add(x.flatten(0, 1), 0, indices, y).view_as(x)
            else:
                q, k, v = self.qkv(x).chunk(3, -1)
                x = x + self.proj(attention(q, k, v, True))
        x = self.norm(x)
        x = self.out(x+self.ff(x))
        seq, state = self.state(x[ix, ends][None], prev)
        context = x[ix, ends] + seq[0]
        # Last letter on the ordinary path, consumed delimiter on the pooled path.
        count = max(1, max(len(w) for _, w in rows))
        ptrs = tensor([[b-int(self.spec.mode == "byte") for _, _, b, _ in ws]+[width]*(count-len(ws))
                       for _, ws in rows], device)
        words = F.pad(x, (0, 0, 0, 1))[ix[:, None], ptrs]
        return words, context, state

    def heads(self, words, context, snapshots=None):
        # All words of the current, already closed clause can be compared.
        taps = F.pad(words, (0, 0, 2, 2)).unfold(1, 5, 1).flatten(2)
        memory = []
        if self.spec.feedback:
            memory = [virtual(snap) for snap in snapshots]
            size = max(map(len, memory))
            if size:
                device = words.device
                arrays = [[ids + [0]*(19-len(ids)) for _, ids in row]
                          + [[0]*19]*(size-len(row)) for row in memory]
                ids = tensor(arrays, device)
                mask = ids[:, :, 0].ne(0)
                vec = self.emb(ids).sum(2)/ids.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
                q = self.qkv(context).chunk(3, -1)[0]
                _, k, v = self.qkv(vec).chunk(3, -1)
                logits = (q[:, None]*k).sum(-1) / k.shape[-1]**0.5
                weights = logits.masked_fill(~mask, -1e4).softmax(-1)*mask
                context = context + self.proj((weights[:, :, None]*v).sum(1))
                # Copy the string from the selected endpoint, never from an embedding.
                vt = F.pad(vec, (0, 0, 2, 2)).unfold(1, 5, 1).flatten(2)
                taps = torch.cat((taps, vt), dim=1)
        c = context[:, None].expand(-1, taps.shape[1], -1)
        tags = self.tags(F.gelu(self.tap(torch.cat((taps, c), dim=2))))
        return tags, self.gate(context), memory


def extract(candidates, logits, gate, query=False):
    # Only learned tags select the words. No comparison to a vocabulary.
    winners = [max(range(6), key=v.__getitem__) for v in logits]
    ents = [i for i, t in enumerate(winners) if t in (1, 2)]
    rels = tuple(t-3 for t in reversed(winners) if t >= 3)
    if query:
        if len(ents) == 1 and winners[ents[0]] == 1 and 1 <= len(rels) <= 4:
            return candidates[ents[0]], rels
        return "", ()
    op = OPS[max(range(4), key=gate.__getitem__)]
    if len(ents) != 2 or len(rels) != 1:
        return Event(op)
    i, j = sorted(ents, key=lambda k: logits[k][2]-logits[k][1])
    margins = [sorted(v)[-1]-sorted(v)[-2] for v, tag in zip(logits, winners) if tag]
    return Event(op, candidates[i], rels[0], candidates[j], min(2**32-1, int(min(margins)*1000000)))


def finite(*xs):
    if not torch.stack([torch.isfinite(x).all() for x in xs]).all().item():
        raise ArithmeticError("non-finite model output")


@torch.inference_mode()
def predict(net, data, timings, sync):
    """Only bytes enter. Answer reads use the final question in the stream protocol."""
    tab = Ledger() if net.spec.graph else None
    events = []
    seq = iter(clauses(data))
    state = None
    total = 0
    while True:
        start = perf_counter_ns()
        lines = list(seq) if net.spec.mixer == "full" else list(islice(seq, BLOCK))
        if not lines:
            break
        rows = pack(lines, net.spec.mode)
        total += len(rows)
        timings["parser_ns"] += perf_counter_ns()-start
        start = perf_counter_ns()
        words, ctx, state = net.encode(rows, state)
        sync()
        timings["encoder_ns"] += perf_counter_ns()-start
        start = perf_counter_ns()
        if tab is None:
            finite(ctx)
            continue
        stride = 1 if net.spec.feedback else len(rows)
        for j in range(0, len(rows), stride):
            # Read strictly before predicting and applying this transition.
            snaps = [tab.snapshot()] if net.spec.feedback else None
            tags, gate, mem = net.heads(words[j:j+stride], ctx[j:j+stride], snaps)
            finite(tags, gate)
            scores, ops = tags.tolist(), gate.tolist()
            for k, (line, ws) in enumerate(rows[j:j+stride]):
                extra = mem[k] if mem else []
                candidates = [w[0] for w in ws]+[z[0] for z in extra]
                logits = scores[k][:len(ws)]+scores[k][words.shape[1]:words.shape[1]+len(extra)]
                if line.endswith(b"?"):
                    query = extract(candidates, logits, ops[k], True)
                    event = Event("ABSTAIN")
                else:
                    query = None
                    event = extract(candidates, logits, ops[k])
                    tab.apply(event)
                events.append(event)
        timings["head_ledger_ns"] += perf_counter_ns()-start
    start = perf_counter_ns()
    if not total:
        raise ValueError("empty stream")
    if tab is None:
        z = net.spell(ctx[-1]).view(LETTERS, ALPHABET)
        finite(z)
        answer = "".join(chr(96+i) if i else "_" for i in z.argmax(-1).tolist()).split("_")[0].title()
        result = Prediction((), ("", ()), answer)
    else:
        if query is None:
            raise ValueError("expected terminal question")
        answer = tab.read(*query).answer if query[0] else ""
        result = Prediction(tuple(events[:-1]), query, answer)
    sync()
    timings["decode_ns"] += perf_counter_ns()-start
    return result
