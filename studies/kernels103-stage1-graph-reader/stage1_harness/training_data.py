"""Deterministic training set order. No dependency on the neural runtime."""
import random
from arms_spec import BLOCK, LENGTHS
from benchmark_gen import archive, BRANCHES, generated
from causal_span_tokenizer import clauses
from graph_ledger import Event


def batches(seed, steps):
    bank = archive()[str(seed)]["train"]
    rng = random.Random(seed)
    for step in range(steps):
        case = generated(seed, LENGTHS[0], step, BRANCHES[(step+7) % len(BRANCHES)], "train")
        lines = list(clauses(case.text))
        # A short training sequence retains every task clause and six background
        # clauses. No test-time compaction or label-based filtering.
        keep = rng.sample([i for i, kind in enumerate(case.kinds) if kind == "prose"], 6)
        rows = [(s, event, ()) for i, (s, event) in enumerate(zip(lines[:-1], case.labels, strict=True))
                if i in keep or case.kinds[i] != "prose"]
        query_index = len(rows)
        q, rs = case.query
        rows.append((lines[-1], Event("ABSTAIN", q), rs))
        while len(rows) < BLOCK:
            kind, _, _, _, s, r, o, line = rng.choice(bank)
            if kind in ("negation", "hypothetical", "attribution", "counterfactual"):
                op = "REJECT"
            elif kind == "retraction":
                op = "RETRACT"
            else:
                op = "WRITE"
            rows.append((line.encode("ascii"), Event(op, s, r, o), ()))
        yield rows, query_index, case.target
