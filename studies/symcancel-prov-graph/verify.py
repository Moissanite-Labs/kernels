"""Standalone CPU verification for the symmetry-cancellation adjudicator.

Runs three layers of checks with zero external dependencies:
1. Algebra: exhaustive basis checks prove both operators have zero residual
   on bias vectors over the rationals.
2. State: synthetic graph replay covers all action sequences, branching,
   ties, retractions, and scramble invariance.
3. Data: recomputes every published summary table from the shipped QUERIES.csv.

Usage: python3 -I -B verify.py
"""
import argparse
import ast
import collections
import csv
import itertools
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adjudicator as M

need = M.need
HERE = Path(__file__).resolve().parent


def rejects(fn, tag):
    try:
        fn()
    except ValueError:
        return
    raise ValueError(tag)


def algebra(m):
    """Prove zero residual on all bias basis vectors over Q."""
    # C3: full 3x3 input basis pins every coefficient.
    for i, j in itertools.product(range(3), repeat=2):
        rows = [[Q((r, k) == (i, j)) for k in range(3)] for r in range(3)]
        expect = tuple(Q(2 if (c + i) % 3 == j else -1, 9) for c in range(3))
        need(m.cyclic(rows) == expect, "C3 matrix")
    # K4: full 4x2 input basis.
    for i, j in itertools.product(range(4), range(2)):
        rows = [[Q((r, k) == (i, j)) for k in range(2)] for r in range(4)]
        expected = (1, -1, -1, 1)[i] * (1 if j == 0 else -1)
        need(m.antisym(rows) == Q(expected, 4), "K4 matrix")
        need(m.antisym(rows[2:] + rows[:2]) == -m.antisym(rows), "swap antisymmetry")
    # Bias vectors: additive letter bias and additive row constant must vanish.
    c3_residuals, k4_residuals = [], []
    for j in range(3):
        v = tuple(Q(i == j) for i in range(3))
        c3_residuals.append(m.cyclic([v] * 3))
        need(m.cyclic([v], fixed=True) == tuple(x - Q(1, 3) for x in v), "fixed mapping")
    for j in range(4):
        bias = [Q(i == j) for i in range(4)]
        rows = [[bias[k ^ swap] + bias[k + 2] for k in range(2)]
                for swap in (0, 1, 0, 1)]
        k4_residuals.append(m.antisym(rows))
    need(c3_residuals == [(0, 0, 0)] * 3 and k4_residuals == [0] * 4, "bias coefficients")
    # Rational signal trials: signal survives, bias cancels.
    for z in range(-20, 21):
        signal = [Q(z + 7, 13), Q(2 * z - 11, 5), Q(-z, 17)]
        letters = [Q(13**23 * z, 37), Q(z - 4, 7), Q(3 * z + 2, 101)]
        pos = [Q(z + 4, 3), Q(7 - z, 19)]
        rows = [[signal[(k - r) % 3] + letters[k] + Q(z - r, 23)
                 for k in range(3)] for r in range(3)]
        out = m.cyclic(rows)
        need(all(type(v) is Q for v in out) and out == tuple(v - sum(signal) / 3 for v in signal),
             "rational C3 signal")
        rows = [[signal[k ^ swap ^ order] + pos[k ^ swap] + letters[k] + Q(order + swap, 11)
                 for k in range(2)] for order in range(2) for swap in range(2)]
        need(type(m.antisym(rows)) is Q and m.antisym(rows) == signal[0] - signal[1], "K4 signal")
    # Classify: argmax with write > retract > ignore tie order.
    for i, action in enumerate(m.ACTIONS):
        need(m.classify([int(k == i) for k in range(3)]) == action, "argmax")
    need(m.classify([1, 1, 1]) == m.WRITE and m.classify([0, 1, 1]) == m.RETRACT, "tie order")
    rejects(lambda: m.cyclic([[1, 2, 3]]), "missing rotations")
    rejects(lambda: m.antisym([[0, 0]] * 3), "missing pair")
    rejects(lambda: m.cyclic([[1, 2]] * 3), "missing letter")
    rejects(lambda: m.antisym([[float("nan"), 0]] * 4), "nonfinite score")
    return dict(C3_matrix_entries=27, K4_matrix_entries=8,
                C3_bias_columns=[list(map(str, v)) for v in c3_residuals],
                K4_bias_columns=list(map(str, k4_residuals)),
                rational_signal_trials=41, residual="0", field="Q")


def synthetic(m):
    """Exhaustive state-machine checks on a synthetic graph."""
    W, R, N = m.ACTIONS
    E = m.Edge
    a = E("Alpha", 0, "Beta", 3, "Alpha named Beta.", "Context one")
    b = E("Alpha", 0, "Gamma", 5, "Alpha named Gamma.", "Context two")
    c = E("Alpha", 0, "Beta", 7, "Cancel Beta.", "Context three")
    d = E("Alpha", 0, "Delta", 9, "Reported Delta.", "Context four")
    u = E("Beta", 1, "East", 4, "Beta named East.", "")
    v = E("Gamma", 1, "West", 6, "Gamma named West.", "")
    w = E("West", 2, "South", 8, "West named South.", "")
    z = E("Wrong", 1, "North", 10, "Wrong named North.", "")
    g = m.Graph([a, u, b, v, c, w, d, z])
    actions = {a: W, b: W, c: R, d: N, u: W, v: W, w: W, z: W}
    q = ("Alpha", (0, 1, 2))
    need(g.find("Alpha", 0, 5) == (a, b) and g.find("Alpha", 1) == (), "key or stop")
    need(g.x["Alpha"] == (a, b, c, d) and g.y["Beta"] == (a, c), "index alignment")
    need(m.candidates(g, q) == (a, u, b, v, c, w, d), "nested reachability")
    need(m.candidates(g, q, 5) == (a, u, b), "prefix candidates")
    need(m.resolve(g, ("Alpha", (0, 1)), actions, 4) == "East", "composition")
    need(m.resolve(g, ("Alpha", (0, 1)), actions, 6) == "West", "chain overwrite")
    need(m.resolve(g, q, actions) == "NONE", "revoked chain")
    need(m.resolve(g, q, actions, 6) == "NONE", "future hop")
    need(m.resolve(g, ("Alpha", ()), actions) == "NONE", "empty query")
    need(m.resolve(g, ("", (0,)), actions) == "NONE", "invalid subject")
    need(m.resolve(g, ("Alpha", (0,)), actions, 2) == "NONE", "future first edge")
    need(m.resolve(g, ("Alpha", (0,)), actions, 3) == "Beta", "exact boundary")
    need(m.resolve(g, q, actions | {c: N}) == "South", "three hops")
    need(m.replay([c, b, a], actions, targeted=True) == "Gamma", "non-targeted holder")
    need(m.replay([a, c], actions, targeted=True) == "NONE", "targeted revoke")
    need(m.replay([d, a], actions) == "Beta", "ignore after write")
    need(m.replay([c, b, a, d], actions) == "NONE", "chronological retract")
    need(m.replay([c, a, b], actions | {b: R, c: W}) == "Beta", "rewrite after cancel")
    rejects(lambda: m.replay([a, u], actions), "mixed keys accepted")
    rejects(lambda: m.replay([a], {a: "unknown"}), "invalid action accepted")
    rejects(lambda: m.Graph([b, a]), "out of order append")
    rejects(lambda: m.Graph([a._replace(t=0)]), "bad offset")
    rejects(lambda: m.candidates(m.Graph([a._replace(t=i + 1) for i in range(25)]), q), "overflow")
    # Exhaustive: all 81 four-action sequences at five prefix lengths.
    for values in itertools.product((W, R, N), repeat=4):
        effects = dict(zip((a, b, c, d), values, strict=True))
        for k in range(5):
            seq = (a, b, c, d)[:k]
            last = next((e for e in reversed(seq) if effects[e] != N), None)
            expected = last.y if last is not None and effects[last] == W else "NONE"
            need(m.replay(reversed(seq), effects) == expected, "exhaustive state replay")
    # Tie-breaking.
    alt = b._replace(t=a.t)
    tied = {a: W, alt: W}
    need(m.replay([alt, a], tied) == "Beta" and m.replay([a, alt], tied, lambda *_: -1)
         == "Gamma", "hybrid tie")
    need(m.choose(b, a, 0) == m.choose(a, b, 0) == a and m.choose(b, a, 1) == b
         and m.choose(a, b, -1) == b, "pair signs")
    # Scramble: entity names rotate, structure preserved.
    shuffled = m.scramble(g)
    need(shuffled.edges[0].x != "Alpha" and shuffled.edges[0].y != "Beta"
         and shuffled.prior_proposals == g.prior_proposals, "scramble endpoints")
    lone = m.scramble(m.Graph([a, u]))
    need(m.resolve(lone, ("Alpha", (0, 1)), dict.fromkeys(lone.edges, W)) == "NONE",
         "scrambled hit")
    # Prompt generation: letter mapping and pair orbit.
    iso = list(m.iso_prompts(g, a))
    need(len(iso) == 3 and list(m.iso_prompts(g, a, True)) == iso[:1], "fixed prompt")
    for r, p in enumerate(iso):
        need(a.prev in p and a.text in p and b.text not in p, "cross edge")
        for i, label in enumerate("ABC"):
            option = m.PROMPTS["options"][(i - r) % 3]
            need(f"{label}. {option}" in p, "letter mapping")
    rows = list(m.pair_prompts(g, a, b))
    need(len(set(rows)) == 4 and list(m.pair_prompts(g, b, a)) == rows[2:] + rows[:2],
         "pair orbit")
    rejects(lambda: list(m.pair_prompts(g, a, b._replace(r=2))), "invalid pair")
    rejects(lambda: list(m.pair_prompts(g, a, a)), "self pair")
    return dict(exhaustive_prefixes=405, masks=True, null_rejected=True, tie_exercised=True)


def recompute_from_csv(m):
    """Recompute every summary table from the shipped QUERIES.csv."""
    csv_path = HERE / "QUERIES.csv"
    summary_path = HERE / "SUMMARY.json"
    need(csv_path.is_file(), "QUERIES.csv missing")
    need(summary_path.is_file(), "SUMMARY.json missing")

    rows = []
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    published = json.loads(summary_path.read_bytes())

    # Recompute group accuracy tables.
    groups = collections.defaultdict(lambda: {"correct": 0, "n": 0})
    SHORT = ("T1", "T2", "T3")
    for r in rows:
        if r["orientation"] != "original":
            continue
        suite, arm = r["suite"], r["arm"]
        hit = int(r["hit"])
        names = [suite]
        if suite in SHORT:
            names.append("T1-T3")
            if r["condition"] == "edit_stress":
                names.append("edit_stress")
        elif suite == "OOD-58":
            names.append("OOD-" + r["length"])
        for name in names:
            key = arm + "/" + name
            groups[key]["correct"] += hit
            groups[key]["n"] += 1

    # Compare against published SUMMARY.json groups.
    mismatches = []
    for key, pub in published["groups"].items():
        got = groups.get(key, {"correct": 0, "n": 0})
        if got["correct"] != pub["correct"] or got["n"] != pub["n"]:
            mismatches.append((key, got, pub))
    need(not mismatches, f"group mismatch: {mismatches[:3]}")

    # Recompute peak_bytes per length.
    peaks = {}
    for r in rows:
        if r["suite"] == "OOD-58" and r["arm"] == "S1-ISO-SYMCANCEL" and r["orientation"] == "original":
            n = r["length"]
            pb = int(r["peak_bytes"]) if r["peak_bytes"] else 0
            peaks[n] = max(peaks.get(n, 0), pb)
    for n, pub_pb in published["peak_bytes"].items():
        need(peaks.get(n, 0) == pub_pb, f"peak_bytes mismatch at {n}")

    # Recompute mean 512K latency.
    total_ns = sum(int(r["ns"]) for r in rows
                   if r["suite"] == "OOD-58" and r["arm"] == "S1-ISO-SYMCANCEL"
                   and r["length"] == "524288" and r["orientation"] == "original"
                   and r["ns"])
    mean_ms = total_ns / 72 / 1e6
    need(abs(mean_ms - published["mean_512k_ms"]) < 0.01, "mean_512k_ms mismatch")

    # Recompute DOC arm statistics.
    doc_stats = {}
    for arm in ("S1-ISO-SYMCANCEL", "S2-PAIRWISE-ANTISYM"):
        doc_rows = [r for r in rows if r["suite"] == "DOC-FRAME-72"
                    and r["arm"] == arm and r["orientation"] == "original"]
        rev_rows = {r["key"]: r for r in rows if r["suite"] == "DOC-FRAME-72"
                    and r["arm"] == arm and r["orientation"] == "reversed"}
        correct = sum(int(r["hit"]) for r in doc_rows)
        order_flips = sum(1 for r in doc_rows
                          if rev_rows.get(r["key"]) and r["answer"] != rev_rows[r["key"]]["answer"])
        doc_stats[arm] = {"correct": correct, "n": len(doc_rows), "order_flips": order_flips}
        pub = published["doc"][arm]
        need(correct == pub["correct"], f"DOC correct mismatch for {arm}")
        need(order_flips == pub["order_flips"], f"DOC order_flips mismatch for {arm}")

    return dict(groups_checked=len(published["groups"]),
                peak_lengths_checked=len(published["peak_bytes"]),
                doc_arms_checked=len(doc_stats),
                mean_512k_ms=round(mean_ms, 4),
                status="PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    # No bare asserts in any shipped Python file.
    for p in HERE.glob("*.py"):
        tree = ast.parse(p.read_text())
        need(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)),
             "bare assert " + p.name)

    result = {"algebra": algebra(M), "state": synthetic(M)}
    result["data"] = recompute_from_csv(M)
    result["status"] = "PASS"
    result["torch_imported"] = "torch" in sys.modules

    if args.output:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("PASS algebra residual 0 | state 405 prefixes | data tables match | "
          + M.pin(result))


if __name__ == "__main__":
    main()
