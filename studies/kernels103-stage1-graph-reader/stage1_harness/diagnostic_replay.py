"""Pure integer replay. No re-encoding or re-running feedback after interventions."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arms_spec import SEEDS
from benchmark_gen import frozen, Output
from graph_ledger import Event, Ledger

DEPLOYED = "ACTUAL_LOCKED"
ORACLE = "ORACLE_CEILING_ONLY"


def replay(case, out):
    if len(case.labels) != len(out.events):
        raise ValueError("alignment")
    tab = Ledger()
    m = Counter(queries=1)
    h = len(case.chain)
    m[f"hop{h}_n"] += 1
    delayed = case.branch in ("cross_update", "cross_retract")
    last = case.chain[-1]
    final = list(case.chain)
    origin = {}
    live_delete = False
    for g, p, kind in zip(case.labels, out.events, case.kinds, strict=True):
        exact = p.triple == g.triple
        if g.valid():
            m["triples"] += 1
            m["exact"] += exact
            for attr in ("s", "r", "o"):
                m[attr+"_exact"] += getattr(p, attr) == getattr(g, attr)
        live = g.valid() and tab.get(g.s, g.r) == g.o
        if g.op in ("WRITE", "REJECT"):
            m["current_to_retract" if g.op == "WRITE" else "negative_to_retract"] += p.op == "RETRACT"
        change = tab.apply(p)
        wrote = change.effect in ("UPDATED", "INSERTED")
        deleted = change.effect == "DELETED"
        if change.evicted is not None:
            origin[change.evicted[:2]] = "eviction"
        if wrote or deleted:
            origin[p.triple[:2]] = "later_change"
        if g.op in ("WRITE", "RETRACT"):
            # Precedence is extraction, authorisation, then admission. An exact
            # insertion can subsequently disappear by eviction or a later edit.
            origin[g.triple[:2]] = ("binding" if not exact else "policy" if p.op != g.op
                                    else "admission" if not (wrote or deleted) else "applied")
        m["evictions"] += change.evicted is not None
        m["writes"] += wrote
        if g.op == "WRITE":
            m["required"] += 1
            m["bound"] += exact
            m["write_ok"] += exact and wrote
            m["gate_given_bound"] += exact and p.op == "WRITE"
            if kind in ("correction", "affirmative", "cross_update"):
                final[-1] = g.triple
                m["corrections"] += 1
                m["corrected"] += exact and wrote and change.old == last[2]
        elif g.op == "RETRACT":
            live_delete = exact and deleted and change.old == g.o
            m["retractions"] += 1
            m["deleted_live"] += live_delete
            m["live_opportunities"] += live
            m["delete_given_live"] += live and live_delete
            m["retract_bound"] += exact
            m["off_target_delete"] += deleted and not live_delete
        elif g.op == "REJECT":
            m["negatives"] += 1
            m["rejected"] += p.op == "REJECT"
            m["false_commits"] += p.op in ("WRITE", "RETRACT")
            m["false_changes"] += wrote or deleted
        elif kind != "prose":
            m["ambiguous"] += 1
            m["abstained"] += p.op == "ABSTAIN"
        else:
            m["prose"] += 1
            m["spurious"] += wrote or deleted
        if kind != "prose":
            m[kind+"_count"] += 1
            m[kind+"_op_ok"] += g.op == p.op
            m["op_n"] += 1
            m["op_ok"] += g.op == p.op
        if g.op in ("WRITE", "RETRACT"):
            m["mutations"] += 1
            m["mutation_ok"] += exact and (wrote if g.op == "WRITE" else live_delete)
    query_ok = out.query == case.query
    m["query_ok"] += query_ok
    answer = tab.read(*out.query).answer if out.query[0] and out.query[1] else ""
    # Deleting an already missing link is never credited.
    ok = query_ok and answer == case.target and (bool(case.target) or live_delete)
    # Also require the earlier path to remain intact. Preserve the original
    # score separately for direct comparison to the historical answer file.
    first = tab.read(*case.query, final).first_broken
    strict = ok and (first == 0 if case.target else first == h)
    m["chain_correct"] += strict
    m["correct"] += ok
    m[f"hop{h}_ok"] += ok
    m[f"hop{h}_strict"] += strict
    if delayed:
        m["cross_n"] += 1
        m["cross_ok"] += strict
    if not query_ok:
        reason = "query"
    else:
        link = first
        if not case.target and link == h and live_delete:
            link = 0
        if link:
            m["cause_"+origin.get(final[link-1][:2], "absent")] += 1
        reason = f"link{link}" if link else "complete" if ok else "edit"
    m["first_"+reason] += 1
    return answer, m


def cells(case, actual, locked=None):
    """Optional common authoriser for the separate binding comparison."""
    ordinary = locked is None
    if locked is None:
        locked = tuple(e.op for e in actual.events)
    for operands in ("actual", "annotated"):
        for decisions in ("locked", "annotated"):
            source = actual.events if operands == "actual" else case.labels
            ops = locked if decisions == "locked" else tuple(e.op for e in case.labels)
            events = tuple(Event(op, *e.triple, p.confidence)
                           for op, e, p in zip(ops, source, actual.events, strict=True))
            key = operands+"_"+decisions
            tag = (DEPLOYED if ordinary else "COMMON_POLICY_ONLY") if key == "actual_locked" else ORACLE
            # Query operands are intervened on the same axis as fact operands.
            out = Output(events, actual.query if operands == "actual" else case.query)
            yield key, tag, replay(case, out)


def anti_game(m):
    return (m["required"] > 0 and 100*m["write_ok"] >= 80*m["required"]
            and 100*m["current_to_retract"] <= 3*m["required"]
            and m["negatives"] > 0 and 100*m["false_commits"] <= 3*m["negatives"]
            and 100*m["rejected"] >= 90*m["negatives"])


def gates(m, fresh):
    def enough(key, den, target):
        return m[den] > 0 and 100*m[key] >= target*m[den]
    return (anti_game(m) and enough("corrected", "corrections", 80)
            and enough("deleted_live", "retractions", 80)
            and (not fresh or enough("abstained", "ambiguous", 80)))


def historical():
    result = {}
    checked = 0
    for seed in SEEDS:
        for case, actual, recorded in frozen(seed):
            for key, tag, (answer, m) in cells(case, actual):
                if tag == DEPLOYED:
                    if (answer, m["correct"]) != recorded:
                        raise ValueError(f"archived answer {case.key}")
                    checked += 1
                if key == "annotated_annotated" and m["correct"] != 1:
                    raise ValueError("unattainable fixture")
                row = result.setdefault(key, {"tag": tag, "all": Counter(), "branches": {}})
                row["all"].update(m)
                row["branches"].setdefault(case.branch, Counter()).update(m)
    if checked != 360:
        raise ValueError("historical coverage")
    return result


if __name__ == "__main__":
    print(json.dumps(historical(), sort_keys=True, indent=2))
