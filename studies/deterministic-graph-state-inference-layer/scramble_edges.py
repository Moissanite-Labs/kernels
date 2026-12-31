#!/usr/bin/env python3
"""scramble_edges.py — MATCHED NULL (b) utility: topology-breaking
scrambled-edge null (0-shared-code, stdlib int only, deterministic).

Reads a JSON edge list on stdin: {"edges": [[src, rel, dst], ...]}
and writes to stdout a scrambled version where the MULTISET of lexical
tokens (src/rel/dst strings) is PRESERVED but the topology is destroyed
by a deterministic LCG Fisher-Yates permutation of dst assignments
(and optionally rel labels). This is the anti-lexical-leakage control:
a graph-state layer that still answers correctly on scrambled edges is
cheating via lexical statistics, not graph state (precedent: scrambled
null must score ~1/648, i.e. chance).

Usage: python3 scramble_edges.py < edges.json > scrambled.json
       python3 scramble_edges.py --rels < edges.json   (also scramble rels)
"""
import json
import sys

MASK64 = (1 << 64) - 1
LCG_A = 6364136223846793005
LCG_C = 1442695040888963407


def check(cond, msg):
    if not cond:
        raise SystemExit("SCRAMBLE_FAIL " + msg)


class Lcg:
    def __init__(self, seed):
        self.state = seed & MASK64

    def next(self):
        self.state = (self.state * LCG_A + LCG_C) & MASK64
        return self.state


def main():
    also_rels = "--rels" in sys.argv
    data = json.load(sys.stdin)
    edges = data["edges"]
    check(isinstance(edges, list) and len(edges) >= 2, "need >=2 edges")
    lcg = Lcg(0x5C12AB1E)
    dsts = [e[2] for e in edges]
    for i in range(len(dsts) - 1, 0, -1):
        j = lcg.next() % (i + 1)
        dsts[i], dsts[j] = dsts[j], dsts[i]
    rels = [e[1] for e in edges]
    if also_rels:
        for i in range(len(rels) - 1, 0, -1):
            j = lcg.next() % (i + 1)
            rels[i], rels[j] = rels[j], rels[i]
    out_edges = [[e[0], rels[i], dsts[i]] for i, e in enumerate(edges)]
    # sanity: lexical multiset preserved exactly
    check(sorted(t for e in edges for t in e) ==
          sorted(t for e in out_edges for t in e), "lexical multiset changed")
    # sanity: topology actually changed (unless degenerate)
    changed = sum(1 for a, b in zip(edges, out_edges) if a != b)
    result = {"scrambled": True, "rels_scrambled": also_rels,
              "edges_changed": changed, "edges_total": len(edges),
              "edges": out_edges}
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


main()
