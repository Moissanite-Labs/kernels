"""All banks in one frozen Instruct process. No classification fitted here."""

from core58 import *
from records58 import *
from pressure48 import pressure


def forward(enc, net, ss, hybrid=False):
    # The two dormant legacy outputs are computed only for the historical comparator.
    out = []
    for start in range(0, len(ss), WINDOW):
        sub = ss[start : start + WINDOW]
        es = enc.encode(sub)
        vals = [None] * len(sub)
        for js, (a, b, c, d) in batches(sub, es):
            x = enc.embed(cuda(a), cuda(b))
            meta = cuda(c)
            ptr = candidates(net["ptr"], x, meta)[: len(js)].tolist()
            if hybrid:
                m = meta[:, :, 2] > 0
                h = net["fact"](x, m)[: len(js)].tolist()
                u = net["time"](x, m)[: len(js)].tolist()
            for k, j in enumerate(js):
                vals[j] = [ptr[k], len(es[j].ids), h[k] if hybrid else None, u[k] if hybrid else None]
            del x, meta
        out.extend(vals)
    return out


def shared_encode(enc, nets, ss):
    # The encoder is identical across seeds. Compute each proposal independently.
    es = enc.encode(ss)
    results = {s: [None] * len(ss) for s in SEEDS}
    for js, (a, b, c, d) in batches(ss, es):
        x = enc.embed(cuda(a), cuda(b))
        meta = cuda(c)
        for s, net in nets.items():
            ptr = candidates(net["ptr"], x, meta)[: len(js)].tolist()
            for j, p in zip(js, ptr, strict=True):
                results[s][j] = [p, len(es[j].ids), None, None]
        del x, meta
    return results


def old_arm(enc, seed, ss, values):
    w = hybrid_w(seed)
    indices = [i for i, v in enumerate(values) if operand(v[0])[2]]
    fs = enc.score([FACT.format(clause=ss[i]) for i in indices], "AN")
    result = [None] * len(ss)
    passed = []
    for i, f in zip(indices, fs, strict=True):
        h = values[i][2]
        result[i] = [h, f, None, None]
        if difference(h) + w["mix_f"] * difference(f) >= w["f"]:
            passed.append(i)
    ts = enc.score([TIME.format(clause=ss[i]) for i in passed], "AR")
    for i, t in zip(passed, ts, strict=True):
        result[i][2:] = [values[i][3], t]
    return result


def ask(enc, ss, ops, arms, w):
    unique = sorted({anonymize(s, op) for s, op in zip(ss, ops, strict=True) if op[2]})
    return {a: dict(zip(unique, semantic(enc, unique, a, w[a]), strict=True)) for a in arms}


def grid(enc, net, seed, prose):
    held, bank = texts(seed)
    other = bank[len(prose) :]
    fresh = domain() == "new"
    hh = forward(enc, net, held, fresh)
    gg = forward(enc, net, other, fresh)
    values = hh + prose + gg
    ss = held + bank
    ptr = [v[0] for v in values]
    lens = [v[1] for v in values]
    ops = list(map(operand, ptr))
    w = parameters(seed)
    answers = ask(enc, ss, ops, [ONLY, VER], w)
    if fresh:
        hy = old_arm(enc, seed, ss, values)
    else:
        hy = [v for p, v in archived(domain(), seed)]
    data = dict(
        pin=sha("\n".join(ss).encode()), ptr=ptr, lens=lens, prompts=answers, hybrid=hy if fresh else None
    )
    store(prefix(seed) + ".data.gz", [data])
    print(
        "grid",
        domain(),
        seed,
        "held",
        len(held),
        "corpus",
        len(bank),
        "distinct prompts",
        len(answers[VER]),
        flush=True,
    )
    n = len(held)
    ev = np.array(
        [
            [op + [routing(a, w[a], s, op, answers, z)[0]] for a in ARMS]
            for s, op, z in zip(bank, ops[n:], hy[n:], strict=True)
        ],
        dtype="<i8",
    )
    sizes = dict(zip(bank, lens[n:], strict=True))
    store(prefix(seed) + ".trials.gz", replay_grid(seed, ev, {s: i for i, s in enumerate(bank)}, sizes))
    return sizes


def replay_grid(seed, ev, idx, lens):
    by = partitions(lens)

    def apply(state, ss):
        values = np.ascontiguousarray(ev[[idx[s] for s in ss]].transpose(1, 0, 2))
        return scan(state, cuda(values)).cpu().numpy()

    for tr in cases(seed):
        parts = list(episodes(tr, lens, by))
        common = parts[0][1]
        j = total = 0
        while total < tr["t"] - 224:
            total += lens[common[j]]
            j += 1
        check(total == tr["t"] - 224, "fork")
        root_state = empty(3)
        main = apply(root_state, common[:j])
        pin = hashlib.sha256(("\n".join(common[:j]) + "\n").encode())
        hashes = [hashlib.sha256(x.tobytes()) for x in main]
        for b, seq, n in parts:
            state = root_state.clone()
            mid = apply(state, seq[j : -1 - n])
            before = state.cpu().numpy().tobytes().hex()
            tail = apply(state, seq[-1 - n :])
            post = state.cpu().numpy().tobytes().hex()
            sh = pin.copy()
            sh.update("\n".join(seq[j:]).encode())
            results = []
            for l, h in enumerate(hashes):
                u = h.copy()
                u.update(mid[l].tobytes())
                u.update(tail[l].tobytes())
                results.append(u.hexdigest())
            yield [tr["t"], tr["i"], b, sh.hexdigest(), len(seq), before, post, results, tail.tolist()]


def separate(enc, net, seed, ss, proposals=None):
    # Never read the grid's events or prompt scores on this path.
    k = obj("LOCK.json")
    arm = k["arm"]
    w = parameters(seed)
    p = [v[0] for v in forward(enc, net, ss)] if proposals is None else proposals
    ops = list(map(operand, p))
    z = ask(enc, ss, ops, [arm], w)
    result = {}
    for s, op, cand in zip(ss, ops, p, strict=True):
        action, f, t = routing(arm, w[arm], s, op, z)
        result[s] = [op + [action], cand, z[arm].get(anonymize(s, op)) if op[2] else None]
    return result


def direct(enc, nets, seed, lengths, byte_candidates):
    # Re-segment all raw paths before batching repeated byte-identical clauses.
    paths = []
    unique = {}
    for part in PARTS:
        select(part)
        for t, i, b, seq in direct_cases(seed, lengths[part]):
            source = sequence_bytes(seq)
            sentences = [s for j, s in boundaries(source)]
            paths.append((part, t, i, b, sha(source), sentences))
            unique.update(dict.fromkeys(sentences))
    # Independent byte-side cache only. Evaluate every seed pointer on each
    # new hidden-state batch and retain its raw proposals for later paths.
    ss = sorted(unique)
    unseen = [s for s in ss if s not in byte_candidates]
    for offset in range(0, len(unseen), WINDOW):
        group = unseen[offset : offset + WINDOW]
        proposals = shared_encode(enc, nets, group)
        for j, text in enumerate(group):
            byte_candidates[text] = {k: v[j][0] for k, v in proposals.items()}
    fresh = separate(enc, nets[seed], seed, ss, [byte_candidates[s][seed] for s in ss])
    store("raw/byte" + str(seed) + ".gz", ([s, *fresh[s]] for s in sorted(fresh)))
    lookup = {s: i for i, s in enumerate(fresh)}
    codes = np.array([row[0] for row in fresh.values()], dtype="<i8")
    records = []
    for part, t, i, b, h, ss in paths:
        state = empty(1)
        events = codes[[lookup[s] for s in ss]]
        acts = scan(state, cuda(events)[None])[0].cpu().numpy()
        records.append(
            [
                part,
                t,
                i,
                b,
                h,
                len(ss),
                sha(events.tobytes()),
                sha(acts.tobytes()),
                acts[-1].tolist(),
                state.cpu().numpy().tobytes().hex(),
            ]
        )
    store("raw/direct" + str(seed) + ".gz", records)
    print("direct", seed, len(paths), len(fresh), "unique clauses", flush=True)


def cuts(enc, net, seed, side):
    for part in PARTS:
        select(part)
        items = list(sides(seed, side))
        texts = sorted({s for h, n, ss in items for s in ss}, reverse=bool(side))
        fresh = separate(enc, net, seed, texts)
        rows = []
        for h, n, ss in items:
            detail = [fresh[s] for s in ss]
            ev = cuda([v[0] for v in detail])[None]
            state = empty(1)
            acts = scan(state, ev[:, :n])[0].tolist()
            pre = state.cpu().numpy().tobytes().hex()
            acts += scan(state, ev[:, n:])[0].tolist()
            rows.append([h, n, detail, acts, pre, state.cpu().numpy().tobytes().hex()])
        store(prefix(seed) + ".cut" + str(side) + ".gz", rows)


def stress():
    rows = []
    events = cuda([pressure(i) for i in range(32)])
    for mode in range(3):
        state = empty(32)
        ops = scan(state, events, mode)
        rows.append([ops.tolist(), state.cpu().numpy().tobytes().hex()])
    store("raw/pressure.gz", rows)


@torch.inference_mode()
def run(stage, board, label):
    enc = Frozen("instruct", label)
    nets = {s: heads(s, True) for s in SEEDS}
    all_prose = shared_encode(enc, nets, prose_list())
    byte_candidates = {}
    for seed in SEEDS:
        net = nets[seed]
        prose = all_prose[seed]
        sizes = {}
        for part in PARTS:
            select(part)
            sizes[part] = grid(enc, net, seed, prose)
        direct(enc, nets, seed, sizes, byte_candidates)
        for side in range(2):
            cuts(enc, net, seed, side)
        print("cuts complete", seed, flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    del nets
    stress()
    enc.finish()
    del enc.net, enc
