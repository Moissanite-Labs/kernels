"""Evaluation uses the same tied BF16 head and fixed-size logit blocks throughout."""

import hashlib
import math
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from experiment import (
    TMP,
    RES,
    BOS,
    ARMS,
    KEYS,
    BASE,
    WIN,
    sha,
    read,
    teacher,
    packed,
    install,
    check,
)


def hidden(m, y):
    x = y.roll(1, 1)
    x[:, 0] = BOS
    return torch.cat(
        [
            m.model(batch.cuda(), use_cache=False).last_hidden_state.flatten(0, 1).cpu()
            for batch in x.split(4)
        ]
    )


def greedy(m, prompts):
    qs = prompts["math"] + prompts["arc"]
    maximum = max(map(len, qs))
    check(maximum + 16 <= 512, "prompt length")
    ids = torch.tensor([[0] * (maximum - len(x)) + x for x in qs], device="cuda")
    mask = (
        torch.arange(maximum, device="cuda")[None, :]
        >= torch.tensor([maximum - len(x) for x in qs], device="cuda")[:, None]
    )
    tokens = []
    cache = None
    for j in range(16):
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)[:, -ids.size(1) :]
        out = m(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        check(torch.isfinite(out.logits).all(), "greedy")
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(ids)
        cache = out.cache
        mask = F.pad(mask, (0, 1), value=True)
    seq = torch.cat(tokens, 1).tolist()
    return dict(math=seq[:8], arc=seq[8:])


def row(s):
    kl, nll, top = s.mean(0).tolist()
    return dict(kl=kl, nll=nll, ppl=math.exp(nll), top1_pct=100 * top, targets=len(s))


def score(head, h, ref, y, key, winner=False, reload=False):
    digest = hashlib.sha256()
    per_block, stats = [], []
    diff = 0.0
    path = TMP / (key + ".logits")
    with (
        path.open("rb" if reload else "wb") if winner or reload else nullcontext()
    ) as f:
        for start in range(0, len(h), 128):
            sl = slice(start, start + 128)
            z = head(h[sl].cuda())
            check(z.dtype == torch.bfloat16 and torch.isfinite(z).all(), "logits")
            if winner or reload:
                raw = z.contiguous().cpu().view(torch.uint8).numpy()
                digest.update(raw)
                per_block.append(hashlib.sha256(raw).hexdigest())
                if reload:
                    buf = bytearray(raw.nbytes)
                    check(f.readinto(buf) == len(buf), "truncated")
                    old = torch.frombuffer(buf, dtype=z.dtype).view_as(z)
                    delta = (old.cuda().float() - z.float()).abs().amax().item()
                    check(math.isfinite(delta), "diff")
                    diff = max(diff, delta)
                    continue
                f.write(raw)
            t = head(ref[sl].cuda())
            lp, lq = t.float().log_softmax(1), z.float().log_softmax(1)
            kl = (lp.exp() * (lp - lq)).sum(1, dtype=torch.float64)
            nll = -lq.gather(1, y.flatten()[sl, None].cuda()).flatten()
            stats.append(torch.stack([kl, nll, z.argmax(1) == t.argmax(1)], 1))
        if reload:
            check(not f.read(1), "extra logits")
    hashes = (
        dict(sha256=digest.hexdigest(), blocks=per_block) if winner or reload else {}
    )
    if reload:
        return dict(targets=len(h), max_abs_logit_diff=diff, **hashes)
    s = torch.cat(stats)
    check(torch.isfinite(s).all() and len(s) == y.numel(), "metrics")
    return dict(**row(s), windows=[row(w) for w in s.split(y.shape[1])], **hashes)


def evaluate(stage, sel, data):
    winner = sel["winner"]
    labels = {k: torch.tensor(data["eval"][k]) for k in KEYS}
    path = TMP / "reference.safetensors"
    if stage == "teacher":
        m = teacher().cuda()
        seq = greedy(m, data["prompts"])
        save_file({k: hidden(m, y) for k, y in labels.items()}, str(path))
        return dict(greedy=seq, reference_sha256=sha(path))
    check(stage in (*ARMS, "reload"), stage)
    reload = stage == "reload"
    storage = read(RES / "storage.json")
    check(
        sha(WIN if reload else BASE)
        == storage["winner_sha256" if reload else "base_sha256"],
        "checkpoint",
    )
    m = packed(WIN if reload else BASE)
    if reload:
        warm = read(RES / (winner + ".json"))["result"]
        proof = {}
        for k, y in labels.items():
            r = score(m.lm_head, hidden(m, y), None, y, k, reload=True)
            r["hash_match"] = all(
                r[q] == warm[k][q] for q in ("sha256", "blocks", "targets")
            )
            proof[k] = r
            print(k, r["sha256"], r["max_abs_logit_diff"], r["hash_match"])
        return proof
    slots = TMP / (stage + ".slots.safetensors")
    check(sha(slots) == sel["slots"][stage], "intervention")
    install(m, load_file(str(slots)))
    tf = read(RES / "teacher.json")["result"]
    check(sha(path) == tf["reference_sha256"], "teacher")
    refs = load_file(str(path))
    seq = greedy(m, data["prompts"])
    results = {}
    for k, y in labels.items():
        r = score(m.lm_head, hidden(m, y), refs[k], y, k, winner=stage == winner)
        if k in seq:
            r.update(
                greedy=seq[k],
                exact16=sum(
                    a == b for a, b in zip(seq[k], tf["greedy"][k], strict=True)
                ),
            )
        print(stage, k, r["kl"], r["ppl"], r["top1_pct"], r.get("exact16"))
        results[k] = r
    return results
