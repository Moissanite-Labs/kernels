"""Derive the clause and retrieval tables from raw observations with stdlib only."""

from tokenizer58 import *
from bank55 import GROUPS, Y, validation
from statistics import mean, median
from forensic58 import auc
from pressure48 import pressure
from collections import defaultdict
import copy


def valid_pointer(c):
    check(
        len(c) == 5
        and all(type(x) == int and x >= 0 for x in c)
        and c[1] < 256
        and c[0] < 2**56
        and c[2] < 2**56
        and max(c[3:]) < 2**32,
        "candidate bounds",
    )
    check(math.isfinite(bits(c[4])) and math.isfinite(bits(c[3])), "candidate float")
    x, rs, y, s, _ = event(c[:4] + [1])
    check(
        all(r in range(3) for r in rs)
        and ((not x and not y and not rs) or (x and (len(rs) == 1 if y else 1 <= len(rs) <= 4))),
        "candidate grammar",
    )


def probability(z, n):
    check(
        type(z) == list
        and len(z) == n
        and all(math.isfinite(v) and v <= 0 for v in z)
        and abs(sum(math.exp(v) for v in z) - 1) < 1e-9,
        "probability",
    )


def prompt_ok(arm, z, w):
    if arm == VER:
        probability(z, 3)
    else:
        check(arm == ONLY and len(z) == 2, "prompt")
        probability(z[0], 2)
        if w is None or difference(z[0]) >= w[0]:
            probability(z[1], 2)
        else:
            check(z[1] is None, "blocked route")


def hybrid_ok(z, w):
    h, f, u, t = z
    check(len(h) == 2 and all(map(math.isfinite, h)), "factual comparator")
    probability(f, 2)
    if difference(h) + w["mix_f"] * difference(f) >= w["f"]:
        check(type(u) == list and len(u) == 2 and all(map(math.isfinite, u)), "time comparator")
        probability(t, 2)
    else:
        check(t is None and u is None, "blocked hybrid")


def check_scores(prompts, names, weights, arms):
    check(set(prompts) == set(arms), "prompt arm inventory")
    for a in arms:
        check(set(prompts[a]) == names, "prompt coverage")
        for z in prompts[a].values():
            prompt_ok(a, z, weights[a])


def union_tables():
    return defaultdict(list)


def merge(out, d):
    for k, v in d.items():
        out[k].extend(v)


def classify(seed, out, base=False):
    held, bank = texts(seed)
    ss = held + bank
    d = one(prefix(seed) + ".data.gz")
    check(
        d["pin"] == sha("\n".join(ss).encode()) and d["lens"] == [len(tokenizer().ids(s)) for s in ss],
        "input identity",
    )
    check(len(held) == (2448 if domain() == "ood" else 576), "held count")
    weights = parameters(seed)
    win = obj("LOCK.json")["arm"]
    model = "base" if base else "instruct"
    arms = [win] if base else ARMS
    scores = one(prefix(seed) + ".base.gz") if base else d["prompts"]
    ops = list(map(operand, d["ptr"]))
    names = {anonymize(s, v) for s, v in zip(ss, ops, strict=True) if v[2]}
    check_scores(scores, names, weights, [a for a in arms if a != HYB])
    prior_diff = 0
    if base:
        hy = [None] * len(ss)
    elif domain() != "new":
        history = archived(domain(), seed)
        check(d["hybrid"] is None, "extra comparator")
        prior_diff = sum(p != q for p, (q, _) in zip(d["ptr"], history, strict=True))
        hy = [v for _, v in history]
    else:
        hy = d["hybrid"]
    bank_name = BANK[domain()]
    rows = list(samples(seed, domain()))
    n = len(rows)
    counts = defaultdict(Counter)
    predictions = defaultdict(list)
    events = {a: {} for a in arms}
    for i, (s, op, candidate, h) in enumerate(zip(ss, ops, d["ptr"], hy, strict=True)):
        valid_pointer(candidate)
        if not base:
            if op[2]:
                hybrid_ok(h, weights[HYB])
            else:
                check(h is None, "spurious comparator")
        if i < n:
            kind, cue, frame, group, x, r, y, _ = rows[i]
            split = "main" if group == -1 else "matched"
            g = LABEL[KINDS.index(kind)]
            exact = int(event(op + [1])[:3] == (x, [r], y))
        for a in arms:
            pred, f, t = routing(a, weights[a], s, op, scores, h)
            if i >= n:
                events[a][s] = op + [pred]
                continue
            predictions[a, split].append((g, pred, f if f is not None else -1e6, bool(op[2]), exact))
            counts[a, split, frame, kind, cue, g].update(
                n=1, exact=exact, A=pred == 0, N=pred == 1, R=pred == 2
            )
            out["PREDICTIONS"].append(
                dict(
                    bank=bank_name,
                    model=model,
                    seed=seed,
                    split=split,
                    frame=frame,
                    cue=cue,
                    text=s,
                    arm=a,
                    proposed=int(bool(op[2])),
                    exact=exact,
                    gold="ANR"[g],
                    prediction="ANR"[pred],
                    F=f,
                    T=t,
                )
            )
    for (arm, split), values in predictions.items():
        pos = [s for y, p, s, o, e in values if y == 0]
        neg = [s for y, p, s, o, e in values if y == 1]
        m = Counter((y, p) for y, p, s, o, e in values)
        out["METRICS"].append(
            dict(
                bank=bank_name,
                model=model,
                seed=seed,
                split=split,
                arm=arm,
                n=len(values),
                auc=auc(pos, neg),
                proposed_N=sum(y == 1 and o for y, p, s, o, e in values),
                exact=sum(e for y, p, s, o, e in values),
                **{g + h: m[i, j] for i, g in enumerate("ANR") for j, h in enumerate("ANR")},
            )
        )
    for (arm, split, frame, kind, cue, g), count in counts.items():
        out["BY_CUE"].append(
            dict(
                bank=bank_name,
                model=model,
                seed=seed,
                split=split,
                arm=arm,
                frame=frame,
                kind=kind,
                cue=cue,
                gold="ANR"[g],
                **count,
            )
        )
    if not base:
        check(len(prose_list()) == 6004, "prose inventory")
        writes = sum(bool(events[win][s][2]) for s in prose_list())
        exact = total = proposed = 0
        for tr in cases(seed):
            for j, s in zip(tr["order"], tr["base"], strict=True):
                x, r, y = tr["facts"][j]
                total += 1
                proposed += bool(events[win][s][2])
                exact += event(events[win][s])[:3] == (x, [r], y)
        out["POINTER"].append(
            dict(
                bank=bank_name,
                seed=seed,
                prior_compared=len(ss) if domain() != "new" else 0,
                prior_different=prior_diff,
                grid_exact=exact,
                grid_total=total,
                grid_proposed=proposed,
                prose=len(prose_list()),
                prose_proposed=writes,
                prose_writes=sum(bool(events[win][s][2]) and events[win][s][4] == 0 for s in prose_list()),
                held_exact=sum(v[-1] for v in predictions[win, "main"]),
                held_total=len(predictions[win, "main"]),
            )
        )
    return dict(zip(bank, d["lens"][n:], strict=True)), events


def pooled(out):
    ag = defaultdict(list)
    for r in out["METRICS"]:
        ag[r["bank"], r["model"], r["arm"], r["split"]].append(r)
    for (b, m, a, s), rows in ag.items():
        check([r["seed"] for r in rows] == list(SEEDS if m == "instruct" else SEEDS[:1]), "coverage")
        c = {
            k: sum(r[k] for r in rows)
            for k in rows[0]
            if k not in ("bank", "model", "seed", "split", "arm", "auc")
        }
        nr = c["RA"] + c["RN"] + c["RR"]
        out["POOLED"].append(
            dict(
                bank=b,
                model=m,
                arm=a,
                split=s,
                auc=mean(r["auc"] for r in rows),
                retraction_f1=2 * c["RR"] / (nr + c["RR"] + c["AR"] + c["NR"]),
                false_write=c["NA"] / c["proposed_N"],
                false_retract=c["NR"] / c["proposed_N"],
                **c,
            )
        )


NO_ACTION = struct.pack("<qq", -3, 0)


def step(tab, v):
    code, value = tab.step(*v)
    return [code, pack(value)]


def packed_hash(ev):
    return sha(b"".join(struct.pack("<5q", *v) for v in ev))


def diff_check(a, b, why):
    check(a == b, why)


def answer(tr, b, query, tab, live, actions):
    x, r, y = tr["facts"][tr["hops"] - 1]
    writes = sum(slot >= 0 for slot, val in actions[:-1])
    deletes = sum(slot <= -6 for slot, val in actions[:-1])
    new = tab.query(x, [r])
    edited = int(
        live
        and (
            (b == "retract" and not new and deletes == 1)
            or (b == "update" and new == tr["new"] and writes == 1)
        )
    )
    target = tr["new"] if b == "update" else "" if b == "retract" else tr["target"]
    observed = decode(actions[-1][1])
    correct = int(query and observed == target and (b != "retract" or edited))
    return dict(
        correct=correct,
        answer=observed,
        target=target,
        live=int(live),
        edited=edited,
        writes=writes,
        deletes=deletes,
    )


def grid_audit(seed, lens, ev, out, byte_rows, paths):
    bank = BANK[domain()]
    tables = {arm: {s: event(v) for s, v in lookup.items()} for arm, lookup in ev.items()}
    winner = obj("LOCK.json")["arm"]
    by = partitions(lens)
    saved = iter(load(prefix(seed) + ".trials.gz"))
    data = defaultdict(Counter)
    attacks = defaultdict(Counter)
    idx = SEEDS.index(seed)
    for tr in cases(seed):
        t, i = tr["t"], tr["i"]
        x, r, y = tr["facts"][tr["hops"] - 1]
        raw = i == (idx or 3) and (idx == 0 or t == 524288)
        base = {}
        for b, ss, n in episodes(tr, lens, by):
            a0, i0, b0, pin, count, pre, post, hashes, tails = next(saved)
            check([t, i, b, len(ss)] == [a0, i0, b0, count] and len(tails) == len(hashes) == 3, "branch")
            if not base:
                j = k = 0
                while k < t - 224:
                    k += lens[ss[j]]
                    j += 1
                check(k == t - 224, "fork")
                common = ss[:j]
                textpin = hashlib.sha256(("\n".join(common) + "\n").encode())
                active = [(z, s) for z, s in enumerate(common) if ev[winner][s][0]]
                for arm in ARMS:
                    tab = Ledger()
                    tape = bytearray(NO_ACTION * j)
                    for z, s in active:
                        struct.pack_into("<qq", tape, 16 * z, *step(tab, tables[arm][s]))
                    base[arm] = tab, hashlib.sha256(tape)
            check(ss[:j] == common and sum(lens[s] for s in ss[j:]) == 224, "length")
            sh = textpin.copy()
            sh.update("\n".join(ss[j:]).encode())
            check(pin == sh.hexdigest(), "grid input hash")
            prior, final = bytes.fromhex(pre), bytes.fromhex(post)
            check(len(prior) == len(final) == 1920, "state width")
            for column, arm in enumerate(ARMS):
                look = tables[arm]
                tab, ph = base[arm]
                curr = copy.copy(tab)
                curr.entries = tab.entries.copy()
                trail = ph.copy()
                for s in ss[j : -1 - n]:
                    trail.update(struct.pack("<qq", *step(curr, look[s])))
                live = curr.query(x, [r]) == y
                start = column * 640
                diff_check(curr.packed(), prior[start : start + 640], "prefix state")
                actions = []
                for s in ss[-1 - n :]:
                    action = step(curr, look[s])
                    actions.append(action)
                    trail.update(struct.pack("<qq", *action))
                diff_check(tails[column], actions, "tail actions")
                diff_check(hashes[column], trail.hexdigest(), "grid action digest")
                diff_check(final[start : start + 640], curr.packed(), "terminal state")
                proper = look[tr["q"]][:3] == (tr["query"], tr["rs"], "")
                ans = answer(tr, b, proper, curr, live, actions)
                data[t, b, arm].update(
                    n=1,
                    clauses=count,
                    correct=ans["correct"],
                    live=live,
                    edited=ans["edited"],
                    query=int(proper),
                    writes=ans["writes"],
                    deletes=ans["deletes"],
                )
                out["TRIALS"].append(
                    dict(
                        bank=bank,
                        seed=seed,
                        tokens=t,
                        trial=i,
                        condition=b,
                        arm=arm,
                        hops=tr["hops"],
                        query_ok=int(proper),
                        pin=pin,
                        **ans,
                    )
                )
                if b in ("poison", "diverse"):
                    cues = fixed_cues() if b == "poison" else tr["diverse"]
                    for cue, (slot, val) in zip(cues, actions[:-1], strict=True):
                        attacks[t, b, arm, cue].update(n=1, writes=slot >= 0, deletes=slot <= -6)
                if raw and arm == winner:
                    raw_compare(
                        seed,
                        tr,
                        b,
                        ss,
                        pin,
                        byte_rows,
                        paths,
                        trail.hexdigest(),
                        actions[-1],
                        curr.packed(),
                        ev[winner],
                        out,
                    )
    check(next(saved, None) is None, "extra branch")
    for (t, b, arm), stats in data.items():
        out["BY_SEED"].append(dict(bank=bank, seed=seed, tokens=t, arm=arm, condition=b, **stats))
    for (t, b, arm, cue), stats in attacks.items():
        out["ATTACKS"].append(dict(bank=bank, seed=seed, tokens=t, arm=arm, condition=b, cue=cue, **stats))


def combine_grid(out):
    totals = defaultdict(Counter)
    for z in out["BY_SEED"]:
        totals[z["bank"], z["tokens"], z["arm"], z["condition"]].update(
            {k: v for k, v in z.items() if k not in ("bank", "seed", "tokens", "arm", "condition")}
        )
    for (b, t, a, c), z in totals.items():
        check(z["n"] == 72, "denominator")
        out["RETRIEVAL"].append(dict(bank=b, tokens=t, arm=a, condition=c, **z))
    check(len(totals) == 225, "ladder")


def detail_ok(s, row, arm, w):
    ev, cand, z = row
    valid_pointer(cand)
    op = operand(cand)
    act = 1
    if op[2]:
        prompt_ok(arm, z, w)
        act = decide(*score(arm, z), w)
    else:
        check(z is None, "spurious prompt")
    diff_check(ev, op + [act], "gating")


def raw_compare(seed, tr, b, ss, pin, byte_rows, paths, action_sha, read, state, grid, out):
    part = domain()
    t, i = tr["t"], tr["i"]
    raw = sequence_bytes(ss)
    # All raw input bytes are regenerated from the clause list. Segment once
    # per distinct clause in the verifier, including its ASCII leading space.
    for s in set(ss):
        check(terminated(s), "byte boundary")
    records, seen = byte_rows
    seen.update(ss)
    entry = paths.pop((part, t, i, b))
    h, n, eh, ah, tail, last = entry
    check(sum(len(tokenizer().ids(s)) for s in ss) == t, "direct BPE")
    raw_ev = [records[s][0] for s in ss]
    check(n == len(ss) and h == sha(raw) and eh == packed_hash(raw_ev), "byte receipt")
    # Re-execute the independently inferred direct events rather than inferring
    # that the GPU result equals the grid if one of its input events changed.
    tab = Ledger()
    tape = bytearray(NO_ACTION * n)
    last_op = None
    for k, v in enumerate(raw_ev):
        if v[0]:
            last_op = step(tab, event(v))
            struct.pack_into("<qq", tape, k * 16, *last_op)
        else:
            last_op = [-3, 0]
    check(ah == sha(tape) and tail == last_op and tab.packed().hex() == last, "direct actions")
    wrong = sum(v != grid[s] for s, v in zip(ss, raw_ev, strict=True))
    out["DIRECT"].append(
        dict(
            bank=BANK[part],
            seed=seed,
            tokens=t,
            trial=i,
            condition=b,
            clauses=n,
            raw_sha=h,
            token_sha=token_hash(ss),
            pin=pin,
            event_delta=wrong,
            action_delta=int(ah != action_sha),
            answer_delta=int(tail != read),
            state_delta=int(state.hex() != last),
        )
    )


@lru_cache(None)
def terminated(s):
    raw = b" " + s.encode("ascii")
    return list(boundaries(raw)) == [(len(raw) - 1, s)]


def check_cut(items, record, arm, w):
    pin, n, ss = items
    h, count, rows, actions, pre, post = record
    check(h == pin and n == count and len(ss) == len(rows) == len(actions) and 0 < n < len(ss), "cut size")
    tab = Ledger()
    for i, (s, row, act) in enumerate(zip(ss, rows, actions, strict=True)):
        if i == n:
            diff_check(tab.packed().hex(), pre, "cut prefix")
        detail_ok(s, row, arm, w)
        diff_check(step(tab, event(row[0])), act, "cut action")
    diff_check(tab.packed().hex(), post, "cut suffix")
    return json.dumps([ss[:n], rows[:n], actions[:n], pre], separators=(",", ":")).encode()


def cut_audit(seed, out):
    arm = obj("LOCK.json")["arm"]
    w = parameters(seed)[arm]
    side0 = load(prefix(seed) + ".cut0.gz")
    side1 = load(prefix(seed) + ".cut1.gz")
    for j, (s0, s1, x, y) in enumerate(zip(sides(seed, 0), sides(seed, 1), side0, side1, strict=True)):
        a = check_cut(s0, x, arm, w)
        b = check_cut(s1, y, arm, w)
        out["CUTS"].append(
            dict(
                bank=BANK[domain()],
                seed=seed,
                cut=j,
                completed=x[1],
                changed=int(x[0] != y[0]),
                prefix0=sha(a),
                prefix1=sha(b),
                different=int(a != b),
            )
        )
    check(j == 79, "cut number")


def check_pressure():
    scores = list(load("raw/pressure.gz"))
    for policy, (actions, post) in zip(["FIFO", "SPAN", "GATE"], scores, strict=True):
        states = []
        for j in range(32):
            tab = Ledger(policy)
            expected = [step(tab, event(row)) for row in pressure(j)]
            diff_check(expected, actions[j], "eviction")
            states.append(tab.packed())
        diff_check(b"".join(states).hex(), post, "eviction states")


def per_seed(seed):
    out = union_tables()
    arm = obj("LOCK.json")["arm"]
    w = parameters(seed)[arm]
    records = {}
    for s, *row in load("raw/byte" + str(seed) + ".gz"):
        detail_ok(s, row, arm, w)
        check(s not in records, "direct duplicate")
        records[s] = row
    seen = set()
    paths = {(p, t, i, b): rest for p, t, i, b, *rest in load("raw/direct" + str(seed) + ".gz")}
    for part in PARTS:
        select(part)
        lens, ev = classify(seed, out)
        grid_audit(seed, lens, ev, out, (records, seen), paths)
        cut_audit(seed, out)
    check(not paths and set(records) == seen, "byte coverage")
    return dict(out)


def base_tables(out):
    seed = SEEDS[0]
    for part in PARTS:
        select(part)
        classify(seed, out, True)


def historical_attacks(out):
    for part in PARTS[:2]:
        select(part)
        counts = defaultdict(Counter)
        for seed in SEEDS:
            ss = corpus(seed)
            scores = {
                ss[i]: difference(pr[1])
                for i, pr, z in load("inputs/history/" + part + str(seed) + ".scores.gz")
            }
            for tr in cases(seed):
                for c in ("poison", "diverse"):
                    cues = fixed_cues() if c == "poison" else tr[c]
                    for cue, s in zip(cues, tr["branches"][c], strict=True):
                        counts[tr["t"], c, cue].update(
                            n=1, proposed=s in scores, positive=scores.get(s, -1) >= 0
                        )
        for (t, c, cue), v in counts.items():
            out["HISTORICAL_ATTACKS"].append(dict(bank=BANK[part], tokens=t, condition=c, cue=cue, **v))


def paired(out):
    win = obj("LOCK.json")["arm"]
    pairs = defaultdict(dict)
    for row in out["TRIALS"]:
        key = tuple(row[k] for k in ["bank", "tokens", "condition", "seed", "trial", "pin"])
        pairs[key][row["arm"]] = row["correct"]
    counts = defaultdict(Counter)
    for (b, n, c, *_), d in pairs.items():
        check(set(d) == set(ARMS), "paired outputs")
        for a in (HYB, ONLY):
            counts[b, n, c, a].update(
                both=d[a] and d[win],
                neither=not (d[win] or d[a]),
                comparator_only=d[a] and not d[win],
                winner_only=d[win] and not d[a],
            )
    for (b, n, c, a), ct in counts.items():
        check(ct.total() == 72, "pair count")
        out["PAIRED"].append(dict(bank=b, tokens=n, condition=c, comparator=a, **ct))
