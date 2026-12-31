#!/usr/bin/env python3
"""gen_adversarial_chains.py — independent adversarial
event-chain generator (0-shared-code, stdlib int only, ZERO floats,
ZERO bare asserts, deterministic across -I -B / -I -O -B / -I -B -W error).

Generates synthetic event logs with ground-truth queries:
  - multi-hop relational composition chains (k hops)
  - variable aliasing / reassignment (latest-write-wins)
  - contradiction cycles (cycle must be detected, not resolved silently)
  - long-context needle retrieval at N in {4096, 8192, 16384, 32768, 65536}

Determinism: own LCG over 64-bit ints (no `random` module, no hash()).
Output: JSON to stdout (stable key order, sort_keys=True).

Usage: python3 gen_adversarial_chains.py [N ...]
"""
import json
import sys

MASK64 = (1 << 64) - 1
LCG_A = 6364136223846793005
LCG_C = 1442695040888963407


class Lcg:
    def __init__(self, seed):
        self.state = seed & MASK64

    def next(self):
        self.state = (self.state * LCG_A + LCG_C) & MASK64
        return self.state

    def below(self, n):
        return self.next() % n


def check(cond, msg):
    if not cond:
        raise SystemExit("GEN_FAIL " + msg)


def name(lcg, prefix, idx):
    return prefix + str(idx) + "_" + str(lcg.below(1 << 20))


def gen_multihop(lcg, hops, fill):
    """Chain v0 -r-> v1 -r-> ... -r-> v_hops, embedded in `fill` distractor
    events. Query: resolve v0 after k hops. Ground truth by construction."""
    events = []
    vars_ = [name(lcg, "v", i) for i in range(hops + 1)]
    rel = "rel" + str(lcg.below(1000))
    for i in range(hops):
        events.append(["rel", vars_[i], rel, vars_[i + 1]])
    for j in range(fill):
        a = name(lcg, "d", j)
        b = name(lcg, "d", j + 100000)
        events.append(["rel", a, "distractor" + str(lcg.below(97)), b])
    # deterministic shuffle (LCG Fisher-Yates) so chain edges are not contiguous
    for i in range(len(events) - 1, 0, -1):
        j = lcg.below(i + 1)
        events[i], events[j] = events[j], events[i]
    queries = []
    for k in range(1, hops + 1):
        queries.append({"q": "hop", "from": vars_[0], "rel": rel, "k": k,
                        "expect": vars_[k]})
    return events, queries


def gen_aliasing(lcg, reassigns, fill):
    """x bound to value, then reassigned `reassigns` times; query must return
    the LATEST value (latest-write-wins), and each intermediate value must be
    retrievable at its own time index (provenance)."""
    events = []
    var = name(lcg, "x", 0)
    values = [name(lcg, "val", i) for i in range(reassigns + 1)]
    timeline = []  # (event_index, value) after each bind
    for i, v in enumerate(values):
        events.append(["bind", var, v])
        timeline.append((len(events) - 1, v))
    for j in range(fill):
        events.append(["bind", name(lcg, "y", j), name(lcg, "w", j)])
    for i in range(len(events) - 1, 0, -1):
        j = lcg.below(i + 1)
        events[i], events[j] = events[j], events[i]
    # recompute timeline after shuffle: track positions of our bind events
    pos = {}
    for idx, ev in enumerate(events):
        if ev[0] == "bind" and ev[1] == var:
            pos.setdefault(ev[2], []).append(idx)
    ordered = sorted(((min(pos[v]), v) for v in values))
    queries = [{"q": "latest", "var": var, "expect": values[-1]}]
    for i, (p, v) in enumerate(ordered):
        queries.append({"q": "at_pos", "var": var, "pos": p, "expect": v})
    return events, queries


def gen_contradiction(lcg, cycle_len, fill):
    """Distinctness cycle: a1 != a2, a2 != a3, ..., a_{n-1} != a_n, a_n != a1
    plus equality chain forcing a1 == a_n -> contradiction. Detector must
    flag the cycle; must NOT silently pick a winner."""
    events = []
    nodes = [name(lcg, "c", i) for i in range(cycle_len)]
    for i in range(cycle_len):
        events.append(["neq", nodes[i], nodes[(i + 1) % cycle_len]])
    # equality chain a1 == a2 == ... == a_n collapses the cycle
    for i in range(cycle_len - 1):
        events.append(["eq", nodes[i], nodes[i + 1]])
    for j in range(fill):
        events.append(["neq", name(lcg, "u", j), name(lcg, "u", j + 50000)])
    for i in range(len(events) - 1, 0, -1):
        j = lcg.below(i + 1)
        events[i], events[j] = events[j], events[i]
    queries = [{"q": "contradiction", "expect": "DETECT",
                "cycle_nodes": nodes}]
    return events, queries


def gen_needle(lcg, n):
    """N events, one needle fact at a deterministic position; query at end."""
    events = []
    needle_pos = lcg.below(n)
    key = name(lcg, "nk", 0)
    val = name(lcg, "nv", 0)
    for i in range(n):
        if i == needle_pos:
            events.append(["bind", key, val])
        else:
            events.append(["bind", name(lcg, "f", i), name(lcg, "g", i)])
    queries = [{"q": "latest", "var": key, "expect": val,
                "needle_pos": needle_pos, "N": n}]
    return events, queries


def main():
    args = sys.argv[1:]
    ns = [int(a) for a in args] if args else [4096, 8192, 16384, 32768, 65536]
    out = {"generator": "gen_adversarial_chains.py", "version": 1, "cases": []}
    total_events = 0
    total_queries = 0
    for n in ns:
        check(n >= 8, "N too small")
        lcg = Lcg(0x5EED + n)
        # multi-hop: hops scale mildly with log2(N)
        hops = 3 + (n.bit_length() % 4)
        fill = max(8, n // 4)
        ev, q = gen_multihop(lcg, hops, fill)
        out["cases"].append({"kind": "multihop", "N": n, "hops": hops,
                             "events": ev, "queries": q})
        total_events += len(ev); total_queries += len(q)

        lcg = Lcg(0xA11A5 + n)
        reassigns = 2 + (n.bit_length() % 3)
        ev, q = gen_aliasing(lcg, reassigns, max(8, n // 4))
        out["cases"].append({"kind": "aliasing", "N": n,
                             "reassigns": reassigns,
                             "events": ev, "queries": q})
        total_events += len(ev); total_queries += len(q)

        lcg = Lcg(0xC0C0A + n)
        cycle_len = 3 + (n.bit_length() % 3)
        ev, q = gen_contradiction(lcg, cycle_len, max(8, n // 4))
        out["cases"].append({"kind": "contradiction", "N": n,
                             "cycle_len": cycle_len,
                             "events": ev, "queries": q})
        total_events += len(ev); total_queries += len(q)

        lcg = Lcg(0xEE011 + n)
        ev, q = gen_needle(lcg, n)
        out["cases"].append({"kind": "needle", "N": n,
                             "events": ev, "queries": q})
        total_events += len(ev); total_queries += len(q)

    out["totals"] = {"cases": len(out["cases"]),
                     "events": total_events, "queries": total_queries}
    sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")


main()
