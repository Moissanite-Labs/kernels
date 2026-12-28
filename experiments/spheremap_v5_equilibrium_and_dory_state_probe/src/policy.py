"""Choose the most work saved with a single host decision per token."""


def threshold(scores, errors, budget):
    bad = sorted(v for v, e in zip(scores, errors) if e)
    if len(bad) <= budget:
        return max(scores)
    return max((v for v in scores if v < bad[budget]), default=-1.0)


def decide(trace, budget):
    rows = []
    for k, (d, flip) in enumerate(zip(trace["delta"][:3], trace["flip"]), 1):
        tau = threshold(d, flip, budget)
        take = [v <= tau for v in d]
        rows.append(
            dict(
                k=k,
                tau=tau,
                saved=sum(take) * (4 - k),
                flips=sum(t and f for t, f in zip(take, flip)),
            )
        )
    return dict(
        best=max(rows, key=lambda r: (r["saved"], -r["flips"], r["k"])), options=rows
    )
