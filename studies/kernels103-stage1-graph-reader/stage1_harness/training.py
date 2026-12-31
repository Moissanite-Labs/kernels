"""Training-only supervision. No training episode uses a held-out example."""
from training_data import batches

import torch
from torch.nn import functional as F

from arms_spec import ALPHABET
from benchmark_gen import REL
from graph_ledger import Ledger, OPS
from reader import character_ids, finite, pack, tensor


def targets(inputs, batch, memory, width, total):
    gold = []
    ops = []
    for i, ((_, words), (_, event, query)) in enumerate(zip(inputs, batch, strict=True)):
        roles = {event.s: 1, event.o: 2}
        allowed = query or (event.r,)
        local = []
        for w, *_ in words:
            if w in roles:
                local.append(roles[w])
            elif w in REL and REL.index(w) in allowed:
                local.append(3+REL.index(w))
            else:
                local.append(0)
        rest = []
        used = set(local)
        if memory:
            for w, _ in memory[i]:
                label = roles.get(w, 0)
                rest.append(label if label not in used else 0)
                used.add(label)
        gold.append(local+[-100]*(width-len(local))+rest+[-100]*(total-width-len(rest)))
        ops.append(-100 if query else OPS.index(event.op))
    return gold, ops


def train(net, seed, steps):
    dev = net.emb.weight.device
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    weights = torch.tensor([0.15, 1, 1, 1, 1, 1], device=dev)
    for batch, q_index, answer in batches(seed, steps):
        inputs = pack([s for s, _, _ in batch], net.spec.mode)
        snapshots = []
        if net.spec.feedback:
            table = Ledger()
            for _, label, _ in batch:
                snapshots.append(table.snapshot())
                table.apply(label)  # previous training clauses only
        words, ctx, _ = net.encode(inputs)
        tags, gate, memory = net.heads(words, ctx, snapshots)
        gold, ops = targets(inputs, batch, memory, words.shape[1], tags.shape[1])
        loss = F.cross_entropy(tags.flatten(0, 1), tensor(gold, dev).flatten(), weight=weights)
        loss = loss + F.cross_entropy(gate, tensor(ops, dev))
        if not net.spec.graph:
            z = net.spell(ctx[q_index]).view(-1, ALPHABET)
            loss = loss + F.cross_entropy(z, tensor(character_ids(answer), dev))
        finite(tags, gate, loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    opt.zero_grad(set_to_none=True)
    finite(*net.parameters())
    net.eval()
