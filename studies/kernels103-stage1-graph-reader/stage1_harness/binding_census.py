"""Count decoder outputs before absent operands are converted to invalid writes."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_gen import archive, SEEDS


def census():
    out = {}
    for seed in SEEDS:
        bank = archive()[str(seed)]
        for d in bank["episodes"]:
            if d["branch"] != "clean":
                continue
            observed = {}
            for k, (_, a, r, b) in d["labels"].items():
                _, _, g, x, rs, y = bank["sentences"][d["ids"][int(k)]]
                category = ("absent" if not x else "read" if not y else
                            "exact" if (x, rs, y) == (a, [r], b) else
                            "reversed" if (x, rs, y) == (b, [r], a) else "other")
                observed[a, r, b] = (category, g)
                for key in (str(seed), "all"):
                    m = out.setdefault(key, Counter())
                    m[category] += 1
                    m[category+"_write_gate"] += g == 0
            for j, edge in enumerate(d["chain"], 1):
                kind, g = observed[tuple(edge)]
                if kind != "exact" or g != 0:
                    for key in (str(seed), "all"):
                        out[key]["first_"+kind] += 1
                        out[key]["first_"+kind+"_write_gate"] += g == 0
                    break
    return out


if __name__ == "__main__":
    print(json.dumps(census(), sort_keys=True, indent=2))
