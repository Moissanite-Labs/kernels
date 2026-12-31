"""Teacher-forced trace. The drafter sees the prompt then committed tokens only."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns as clock

sys.dont_write_bytecode = True
if __name__ == "__main__":
    from importlib.util import find_spec

    if find_spec("tokenizers") is None:
        env_python = Path.home() / ".venvs/aletheia-gpu/bin/python"
        if Path(sys.prefix) == env_python.parent.parent:
            raise RuntimeError("Install the release requirements")
        os.execv(str(env_python), [str(env_python), "-I", "-B", *sys.argv])
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dawg_tree import DAWG
from workloads import CORPUS, LIMIT, POLICY, RELEASE, cases, load_lookup, sha

pld = load_lookup()


def footprint(obj):
    """Deep retained Python bytes. Count shared objects once per index."""
    seen = set()

    def visit(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        size = sys.getsizeof(x)
        if isinstance(x, dict):
            return size + sum(visit(k) + visit(v) for k, v in x.items())
        if isinstance(x, (list, tuple)):
            return size + sum(map(visit, x))
        return size + sum(visit(getattr(x, k)) for k in getattr(x, "__slots__", ()))

    return visit(obj)


def replay(prompt, target, width, tree, measure_size=False):
    h = prompt.copy()
    start = clock()
    index = DAWG(h) if tree else pld.index(h, width)
    build = clock() - start
    draft = updates = miss = tail = branches = nodes = hits = matched = 0
    lengths = []
    cursor = 0
    while cursor < len(target):
        begin = clock()
        if cursor + width > LIMIT:
            proposal = None
            tail += 1
        elif tree:
            proposal = index.draft_tree(max_nodes=width, **POLICY)
            if len(proposal) == 1:
                proposal = None
        else:
            proposal = pld.draft(index, h)
        draft += clock() - begin
        # Reveal the reference only after the proposal is fixed. Off-path
        # predictions are irrelevant to the exact greedy walk.
        n = 1
        if proposal is None:
            miss += 1
        elif tree:
            nodes += len(proposal)
            children = {
                (p, proposal.tokens[i]): i for i, p in enumerate(proposal.parent) if i
            }
            branches += int(len(set(proposal.parent[1:])) < len(proposal) - 1)
            u = 0
            while cursor + n < len(target):
                v = children.get((u, target[cursor + n - 1]))
                if v is None:
                    break
                matched += int(v != u + 1)
                n += 1
                u = v
        else:
            nodes += width
            predictions = target[cursor : cursor + width] + [-1] * max(
                0, cursor + width - len(target)
            )
            n = min(pld.commit_length(proposal, predictions), len(target) - cursor)
        accepted = target[cursor : cursor + n]
        h.extend(accepted)
        if tree:
            begin = clock()
            for t in accepted:
                index.extend(t)
            updates += clock() - begin
        hits += n - 1
        lengths.append(n)
        cursor += n
    if h[len(prompt) :] != target or hits + len(lengths) != len(target):
        raise RuntimeError("bad oracle walk")
    return dict(
        tokens=len(target),
        steps=len(lengths),
        hits=hits,
        bypass=miss,
        tail=tail,
        branched=branches,
        nonadjacent_hits=matched,
        proposed_nodes=nodes,
        commit_lengths=lengths,
        index_bytes=footprint(index) if measure_size else 0,
        build_ns=build,
        draft_ns=draft,
        update_ns=updates,
        total_ns=build + draft + updates,
    )


def summarize(rows):
    out = []
    for regime, arm in dict.fromkeys((r["regime"], r["arm"]) for r in rows):
        group = [r for r in rows if (r["regime"], r["arm"]) == (regime, arm)]

        def total(k):
            return sum(r[k] for r in group)

        steps = total("steps")
        out.append(
            dict(
                regime=regime,
                arm=arm,
                steps=steps,
                tokens=total("tokens"),
                hits=total("hits"),
                emitted_per_step=total("tokens") / steps,
                hits_per_step=total("hits") / steps,
                bypass_pct=total("bypass") * 100 / steps,
                tail=total("tail"),
                branched=total("branched"),
                draft_us=total("draft_ns") / steps / 1000,
                inclusive_us=total("total_ns") / steps / 1000,
                mean_kib=total("index_bytes") / len(group) / 1024,
            )
        )
    return out


def main():
    rows = []
    for slug, regime, prompt, target in cases(True):
        for tree, width in ((False, 4), (False, 8), (True, 8), (True, 12), (True, 16)):
            row = replay(prompt, target, width, tree, True)
            repeats = [replay(prompt, target, width, tree) for _ in range(9)]
            for key in ("build_ns", "draft_ns", "update_ns", "total_ns"):
                row[key] = statistics.median(t[key] for t in repeats)
            rows.append(
                dict(
                    name=slug,
                    regime=regime,
                    prompt_tokens=len(prompt),
                    arm=("tree" if tree else "pld") + str(width),
                    **row,
                )
            )
    print(
        json.dumps(
            dict(
                tokenizer=sha(RELEASE / "tokenizer.json"),
                corpus=sha(CORPUS),
                policy=POLICY,
                limit=LIMIT,
                repeats=9,
                summary=summarize(rows),
                tasks=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
