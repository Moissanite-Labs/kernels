"""Common ordering and decoding. GPU routines supply the observation arrays."""

from causes48 import *
from semantic58 import *
from ledger48 import event, pack, Ledger
from collections import Counter
import struct


def one(path):
    (row,) = load(path)
    return row


def prefix(seed):
    return "raw/" + domain() + str(seed)


def archived(part, seed):
    base = "inputs/history/" + part + str(seed)
    held = one(base + ".ood.gz")
    check(held["pin"] == sha("\n".join(r[-1] for r in samples(seed, part)).encode()), "historical text")
    hs = []
    for (cand, _, h), (_, f, t, u) in zip(held["stage"], held["prompts"], strict=True):
        hs.append([cand, [h, f, u, t if u is not None else None] if f is not None else None])
    sc = {i: pr for i, pr, _ in load(base + ".scores.gz")}
    for i, (cand, _, h) in enumerate(load(base + ".stage.gz")):
        _, f, t, u = sc.get(i, [None] * 4)
        hs.append([cand, [h, f, u, t] if f is not None else None])
    return hs


def texts(seed):
    return [r[-1] for r in samples(seed, domain())], corpus(seed)


def routing(arm, w, s, op, answers, hy=None):
    if not op[2]:
        return 1, None, None
    if arm == HYB:
        f, t = hybrid_scores(hy, w)
        thresholds = [w["f"], w["a"]]
    else:
        f, t = score(arm, answers[arm][anonymize(s, op)])
        thresholds = w
    return decide(f, t, thresholds), f, t if f >= thresholds[0] else None


def parameters(seed):
    k = obj("LOCK.json")
    return {a: v["thresholds"] for a, v in k["fits"].items()} | {HYB: k["hybrid"][str(seed)]}


def sequence_bytes(ss):
    return b" " + b" ".join(s.encode("ascii") for s in ss)


def direct_cases(seed, lens):
    idx = SEEDS.index(seed)
    by = partitions(lens)
    for t in LENGTHS if idx == 0 else LENGTHS[-1:]:
        for branch, seq, _ in episodes(trial(seed, t, idx or 3), lens, by):
            yield t, idx or 3, branch, seq


def sides(seed, side):
    for left, a, b in counterfactuals(seed):
        raw = left + (a, b)[side]
        items = list(boundaries(raw))
        yield sha(raw), sum(j < len(left) for j, s in items), [s for j, s in items]
