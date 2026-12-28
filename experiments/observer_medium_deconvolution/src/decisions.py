import math
from statistics import mean


def decide(data, mode):
    q, pair = data["quality"], data["paired"]
    tests = {"sampling": all(90 <= r["measured_hz"] <= 110 and r["max_sample_gap_s"] <= .05
                             for r in data["runs"])}
    if mode in ("lens", "pilot"):
        main = "rank8" if mode == "lens" else "pilot"
        p = q[main]
        n = len(p["windows"])
        def wins(key, field):
            return sum(a[field] < b[field] for a, b in zip(p["windows"], q[key]["windows"], strict=True))
        for key, arm in q.items():
            if key == main:
                continue
            tests[key+"_joint"] = all(p[field] < arm[field] for field in ("kl", "ppl", "cal"))
        tests.update(top1=p["top1"] >= q["raw"]["top1"]-.10,
                     latency=pair["raw"]["latency"] <= 1.02,
                     energy=pair["raw"]["tok_per_j"] >= .98,
                     kl_effect=0 <= p["kl"] <= (.995 if mode == "lens" else .98)*q["raw"]["kl"],
                     raw_effect=math.log(q["raw"]["ppl"]/p["ppl"]) >= (1e-4 if mode == "lens" else 1e-5),
                     consistency=all(wins("raw", j) >= .625*n for j in (0, 1, 2)))
        if mode == "lens":
            tests["local"] = all(data["local_mse"][main] < data["local_mse"][k]
                                 for k in ("raw", "orth", "scramble", "dark"))
        if mode == "pilot":
            ratios = data["transfer"]
            tests["transfer"] = ratios["pilot"]["ratio"] <= .95 and all(
                ratios["pilot"]["ratio"] < v["ratio"] for k, v in ratios.items() if k != "pilot")
            tests["both_heads"] = max(ratios["pilot"]["head"]) < 1.
    else:
        def acc(key, hard=False):
            return mean(int(a == b) for a, b, h in zip(q[key]["pred"], data["labels"], data["hops"], strict=True)
                        if not hard or h > 2)
        loss = {k: mean(v["loss"]) for k, v in q.items()}
        f = "innovation"
        tests.update(need=acc("B")-acc("A") >= .10 and acc("B", True)-acc("A", True) >= .25,
                     shallow=acc(f) > acc("A") and loss[f] < loss["A"],
                     deep=all(acc(f) >= acc(k)-.01 and loss[f] <= 1.02*loss[k] for k in ("B", "C")),
                     budget=all(pair[k]["speed"] >= 1.25 and pair[k]["tok_per_j"] >= 1.25
                                for k in ("B", "C")),
                     margin=acc(f) >= acc("margin") and loss[f] <= loss["margin"] and
                            pair["margin"]["speed"] >= 1 and pair["margin"]["tok_per_j"] >= 1 and
                            (loss[f] <= .995*loss["margin"] or pair["margin"]["speed"] >= 1.02))
        for key in ("small", "perm", "iso", "scramble"):
            tests[key] = (loss[f] < loss[key] and acc(f) >= acc(key) and
                          pair[key]["latency"] <= 1.02 and pair[key]["tok_per_j"] >= .98)
    return tests
