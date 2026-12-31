"""Mutation testing for the symmetry-cancellation adjudicator.

Compiles single-site mutants in memory and confirms the verifier kills every
one. Never patches files on disk.

Usage: python3 -I -B mutate.py
"""
import collections
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adjudicator as M
from verify import algebra, synthetic

HERE = Path(__file__).resolve().parent

EDITS = {
    "C3": [
        ("repeat rotation", "(1, 2, 0), (2, 0, 1)", "(1, 2, 0), (1, 2, 0)"),
        ("reverse orbit", "(1, 2, 0), (2, 0, 1)", "(2, 0, 1), (1, 2, 0)"),
        ("skip centering", "mean = sum(row) / 3", "mean = 0"),
        ("wrong center", "mean = sum(row) / 3", "mean = sum(row) / 2"),
        ("unnormalized", "/ len(maps)", "/ 1"),
        ("forget permutation", "(row[m[c]] - mean)", "(row[c] - mean)"),
        ("swap semantic class", "(row[m[c]] - mean)", "(row[m[(c+1)%3]] - mean)"),
        ("prefer smallest", "ACTIONS[max(", "ACTIONS[min("),
        ("reject rational", "(int, Fraction)", "(int,)"),
    ],
    "K4": [
        ("repeat last", "(1, 0), (1, 1)", "(1, 0), (1, 0)"),
        ("ignore order", "order ^ label", "label"),
        ("ignore letter", "order ^ label", "order"),
        ("invert signs", "left - right", "right - left"),
        ("sum logits", "left - right", "left + right"),
        ("halve orbit", "(left - right) / 4", "(left - right) / 8"),
        ("reverse winner", "a if delta > 0 else b", "b if delta > 0 else a"),
        ("tie by first", "return min(a, b)", "return a"),
    ],
    "state": [
        ("backwards", "sorted(events, key=lambda e: (e.t, e))",
         "sorted(events, reverse=True, key=lambda e: (e.t, e))"),
        ("first write wins", "if writes:", "if writes and current == NONE:"),
        ("ignore all writes", "if writes:", "if False:"),
        ("write subject", "current = winner.y", "current = winner.x"),
        ("ignore retract", "if actions[e] == RETRACT and", "if False and"),
        ("retract writes", "current = NONE\n    return current", "current = e.y\n    return current"),
        ("unknown action", "actions[e] in ACTIONS", "True"),
        ("empty route", "if not x or not route:", "if not x:"),
        ("one hop only", "for r in route:\n        x = replay", "for r in route[:1]:\n        x = replay"),
        ("route reversal", "for r in route:\n        x = replay", "for r in reversed(route):\n        x = replay"),
    ],
    "graph": [
        ("right-open", "or e.t <= stop)", "or e.t < stop)"),
        ("leak future", "or e.t <= stop)", "or True)"),
        ("reverse lookup", "self.xr.get((x, r)", "self.xr.get((r, x)"),
        ("omit branch", "for a in sorted(frontier)", "for a in sorted(frontier)[:1]"),
        ("BFS stays put", "frontier = {e.y for e in hop}", "frontier = {e.x for e in hop}"),
        ("overflow allowed", "len(found) <= 24", "len(found) <= 25"),
        ("mutable order", "e.t >= last", "True"),
        ("zero time", "e.t > 0", "e.t >= 0"),
    ],
}


def run_core(m):
    algebra(m)
    synthetic(m)


def campaign():
    run_core(M)
    source = (HERE / "adjudicator.py").read_text()
    results, unique = [], set()
    for group, edits in EDITS.items():
        for label, old, new in edits:
            M.need(source.count(old) == 1, "edit site " + label)
            code = source.replace(old, new)
            digest = M.pin(code)
            M.need(digest not in unique and old != new, "duplicate mutant")
            unique.add(digest)
            mutant = types.ModuleType("mutant")
            mutant.__file__ = str(HERE / "adjudicator.py")
            exec(compile(code, str(HERE / "adjudicator.py"), "exec"), mutant.__dict__)
            try:
                run_core(mutant)
            except ValueError as failure:
                reason = str(failure)
            else:
                reason = ""
            results.append(dict(group=group, name=label, sha256_source=digest,
                                killed=bool(reason), check=reason))
    survivors = [r["name"] for r in results if not r["killed"]]
    return dict(total=len(results), killed=len(results) - len(survivors),
                survivors=survivors,
                groups=dict(collections.Counter(r["group"] for r in results)),
                results=results)


def main():
    result = campaign()
    M.need(result["total"] >= 30 and not result["survivors"],
           "survived " + str(result["survivors"]))
    print(f"PASS {result['killed']}/{result['total']} killed | " + M.pin(result))


if __name__ == "__main__":
    main()
