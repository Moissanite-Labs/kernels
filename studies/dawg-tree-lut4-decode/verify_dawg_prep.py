"""Independent black-box checks. All expected results are built from raw tokens.

No candidate helper computes an oracle value. The shipped tokenizer supplies
the alphabet. CPU hybrid and CUDA compilation checks run in separate processes.
"""

import ast
import bisect
from collections import Counter, defaultdict
import hashlib
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RELEASE = Path.home() / "hf-releases/Dory-2.0-4B-SphereMap-v4-LUT4-Deconv"
PY = Path.home() / ".venvs/aletheia-gpu/bin/python"


class Failed(Exception):
    pass


def need(condition, reason):
    if not condition:
        raise Failed(reason)


def rejects(fn, exc):
    try:
        fn()
    except exc:
        return
    raise Failed("invalid input accepted")


def load_candidate(code):
    mod = ModuleType("candidate")
    exec(compile(code, "dawg_tree.py", "exec"), vars(mod))
    return mod


def automata(m, short):
    rng = random.Random(317)
    seqs = [
        [1, 2, 2, 3, 2, 1, 3, 2, 2, 1],
        [3] * 14,
        [1, 2] * 8,
        list(range(14)),
        [1] + [2] * 14,
        [1, 2, 3, 1, 2, 4, 1, 2, 3, 1, 2, 5],
        list(map(ord, "mississippi")),
        [-5, 131071, -5, -5, 131071],
    ]
    for i in range(3 if short else 95):
        seqs.append([rng.randrange(2 + i % 9) for _ in range(rng.randint(6, 20))])
    queries = prefixes = links = 0
    for data in seqs:
        need(m.DAWG(data).find(data) is not None, "batch construction")
        d = m.DAWG()
        need(d.find([]) == 0 and d.stats(0) == (1, -1), "empty word")
        for n, tok in enumerate(data, 1):
            prefixes += 1
            returned = d.extend(tok)
            word = tuple(data[:n])
            need(
                d.last == returned == d.find(word) and d.size == n and d.token == tok,
                "last prefix",
            )
            need(len(d.states) <= 2 * n and d.states[0].link == -1, "state bound/root")
            ends = defaultdict(list)
            edges = defaultdict(Counter)
            for end in range(n + 1):
                for start in range(end + 1):
                    w = word[start:end]
                    ends[w].append(end - 1)
                    if end < n:
                        edges[w][word[end]] += 1
            ids = {}
            classes = {}
            for w, pos in ends.items():
                queries += 1
                v = d.find(w)
                need(v is not None, "missing substring")
                need(classes.setdefault(tuple(pos), v) == v, "equivalence classes")
                ids[w] = v
                need(
                    (d.endpos_count(v), d.last_pos(v)) == (len(pos), pos[-1]),
                    "count or recency",
                )
                need(d.transition_counts(v) == dict(edges[w]), "transition frequencies")
                need(d.find(w + (200000,)) is None, "false positive")
            need(len(classes) == len(d.states) == len(set(ids.values())), "minimality")
            maximum = defaultdict(int)
            for w, v in ids.items():
                maximum[v] = max(maximum[v], len(w))
            for w, v in ids.items():
                state = d.states[v]
                need(
                    state.length == maximum[v],
                    "class length",
                )
                if len(w) == state.length and w:
                    links += 1
                    suffix = next(
                        w[i:] for i in range(1, len(w) + 1) if ends[w[i:]] != ends[w]
                    )
                    need(
                        state.link == ids[suffix]
                        and v in d.states[state.link].children,
                        "longest proper suffix class",
                    )
                    need(
                        state.edges == {t: ids[w + (t,)] for t in edges[w]},
                        "edge destinations",
                    )
            need(set(s.length for s in d.states) <= set(range(n + 1)), "state lengths")
            for q in (
                word,
                (1111,) + word[-3:],
                word + (1111,),
                tuple(rng.randrange(4) for _ in range(8)),
            ):
                suffix = next(q[i:] for i in range(len(q) + 1) if q[i:] in ids)
                need(d.longest_suffix(q) == (ids[suffix], len(suffix)), "longest match")
    if not short:
        d = m.DAWG([7] * 12000)
        need(d.stats(d.find([7])) == (12000, 11999), "deep iterative aggregate")
    return dict(sequences=len(seqs), prefixes=prefixes, substrings=queries, links=links)


def reference_tree(data, context, budget, depth, branch, minimum):
    """Backward comparisons against every viable prior endpoint. No automaton."""
    locations = defaultdict(list)
    for i in range(minimum, len(data)):
        locations[tuple(data[i - minimum : i])].append(i)
    pending = []
    records = [(-1, context[-1], ())]

    def expand(i, score):
        ext = records[i][2]
        if len(ext) >= depth:
            return
        h = tuple(context) + ext
        best = 0
        votes = Counter()
        recent = {}
        for stop in locations[h[-minimum:]]:
            size = minimum
            while size < min(stop, len(h)) and data[stop - size - 1] == h[-size - 1]:
                size += 1
            if size > best:
                best = size
                votes.clear()
                recent.clear()
            if size == best:
                votes[data[stop]] += 1
                recent[data[stop]] = stop
        ranked = sorted(votes, key=lambda t: (-votes[t], -recent[t], t))
        for tok in ranked[:branch]:
            value = score * 0.9 * (votes[tok] / sum(votes.values()))
            pending.append((-value, -recent[tok], tok, i))

    expand(0, 1.0)
    while pending and len(records) < budget:
        best = min(pending)
        pending.remove(best)
        neg, _, tok, p = best
        records.append((p, tok, records[p][2] + (tok,)))
        expand(len(records) - 1, -neg)
    return records


def topology(tree, expected):
    n = len(expected)
    need(
        len(tree) == n and len(tree.tokens) == n and len(tree.tree_mask) == n,
        "node count",
    )
    paths = []
    for i, (p, tok, path) in enumerate(expected):
        need(tree.parent[i] == p and tree.tokens[i] == tok, "priority or parent")
        need(tree.depth[i] == tree.pos_delta[i] == len(path), "position")
        ancestors = [*paths[p], i] if i else [0]
        paths.append(ancestors)
        mask = tree.tree_mask[i]
        need(len(mask) == n and all(type(x) is bool for x in mask), "boolean shape")
        need(
            [j for j, ok in enumerate(mask) if ok] == ancestors, "exact causal ancestry"
        )
        for ancestor in ancestors:
            need(
                all(
                    not bit or mask[k] for k, bit in enumerate(tree.tree_mask[ancestor])
                ),
                "transitivity",
            )


def drafts(m, short):
    rng = random.Random(541)
    cases = branched = 0
    examples = [
        [1, 2, 5, 3, 1, 2, 4, 3, 1, 2, 4, 3, 1, 2, 7, 3, 1, 2],
        [1, 2, 3, 1, 2],
        [1, 1, 1],
        [0, 1, 2],
        [1, 2, 6, 9, 1, 2, 7, 8, 1, 2],
        [1, 2, 1, 3, 1, 4, 1, 3, 1, 2, 1, 3, 1],
        [1, 2, 3, 4] * 8,
    ]
    examples.extend(
        [rng.randrange(2 + i % 4) for _ in range(40)]
        for i in range(12 if short else 240)
    )
    for h in examples:
        d = m.DAWG(h)
        for args in (
            (16, 8, 3, 2),
            (8, 2, 1, 2),
            (5, 4, 2, 3),
            (1, 3, 3, 2),
            (4, 0, 3, 2),
        ):
            exp = reference_tree(h, h, *args)
            actual = m.draft_tree(h, *args)
            topology(actual, exp)
            need(
                actual == d.draft_tree(None, *args) == d.draft_tree(h, *args),
                "online/batch divergence",
            )
            branched += int(len(set(actual.parent)) < len(actual))
            cases += 1
        ext = [999] + h[1:6]
        topology(d.draft_tree(ext, 12, 5, 2, 2), reference_tree(h, ext, 12, 5, 2, 2))
    need(branched > 0, "branch coverage")
    rejects(lambda: m.DAWG().extend(0.5), TypeError)
    rejects(lambda: m.draft_tree([]), ValueError)
    rejects(lambda: m.DAWG(h).draft_tree([]), ValueError)
    for kw in (
        dict(min_match=1),
        dict(max_depth=-1),
        dict(max_nodes=0),
        dict(max_branch=0),
    ):
        rejects(lambda: m.draft_tree(h, **kw), ValueError)
    return dict(cases=cases, branched=branched)


def rollouts(m, short):
    rand = random.Random(419)
    result = Counter()
    for case in range(60 if short else 800):
        # Random prefix sets with a guaranteed deep spine and alternate forks.
        d = rand.randint(2, 8)
        tokens = [rand.randrange(10)]
        parent = [-1]
        paths = [()]
        for i in range(d):
            t = rand.randrange(1, 10)
            tokens.append(t)
            parent.append(i)
            paths.append(paths[i] + (t,))
        while len(tokens) < 16:
            p = rand.choice([i for i, x in enumerate(paths) if len(x) < d])
            t = rand.randrange(10)
            if paths[p] + (t,) not in paths:
                tokens.append(t)
                parent.append(p)
                paths.append(paths[p] + (t,))
        depths = tuple(map(len, paths))
        masks = tuple(
            tuple(word[: len(path)] == path for path in paths) for word in paths
        )
        tree = m.Tree(tuple(tokens), tuple(parent), depths, depths, masks)
        topology(tree, list(zip(parent, tokens, paths)))
        # This target is keyed by the actual prefix. Generate a sequential
        # transcript independently of child pointers and of the candidate walk.
        scores = {k: [rand.randrange(-3, 4) for _ in range(12)] for k in paths}
        goal = paths[d] if case % 4 == 0 else rand.choice(paths[1:])
        if case % 4 in (0, 1):
            for j, t in enumerate(goal):
                scores[goal[:j]][t] = 8
                scores[goal[:j]][11] = 8
            result["ties"] += 1
        if case % 4 == 2:
            scores[()][10] = 10
        logits = [scores[k] for k in paths]
        eos = (goal[0],) if case % 7 == 1 else ()
        limit = rand.randint(1, d) if case % 9 == 2 else d + 1
        target_rng = random.Random(case)
        candidate_rng = random.Random(case)
        for sampled in (False, True):
            emitted = ()
            indices = []
            while emitted in scores:
                indices.append(paths.index(emitted))
                row = scores[emitted]
                if sampled:
                    cdf = list(accumulate(math.exp((a - max(row)) / 0.75) for a in row))
                    token = bisect.bisect_right(cdf, target_rng.random() * cdf[-1])
                else:
                    token = max(range(len(row)), key=row.__getitem__)
                emitted += (token,)
                if token in eos or len(emitted) == limit:
                    break
            if sampled:
                got = m.verify_stochastic_tree(
                    tree, logits, candidate_rng, eos, limit, 0.75
                )
                need(
                    target_rng.getstate() == candidate_rng.getstate(),
                    "sample draw count",
                )
                result["stochastic"] += 1
            else:
                got = m.verify_greedy_tree(tree, logits, eos, limit)
                result["greedy"] += 1
                result["root_misses"] += int(
                    len(emitted) == 1 and emitted not in scores
                )
                result["full_depth"] += int(len(emitted) == d + 1)
                result["side_paths"] += int(indices != list(range(len(indices))))
            need(
                got.emitted == emitted and 1 <= len(got.emitted) <= d + 1,
                "target stream",
            )
            need(got.accepted_node_indices == tuple(indices), "KV path")
            need(
                tuple(tokens[j] for j in indices) == (tokens[0],) + emitted[:-1],
                "contiguous commit",
            )
    single = m.draft_tree([1])
    need(
        m.verify_greedy_tree(single, [[-math.inf, 1.0, 1.0]]).emitted == (1,),
        "masked tie",
    )

    class Zero:
        def random(self):
            return 0.0

    need(
        m.verify_stochastic_tree(single, [[-math.inf, 0.0]], Zero()).emitted == (1,),
        "zero mass",
    )
    chain = m.draft_tree([0, 0, 0], max_nodes=4)
    need(
        m.verify_stochastic_tree(chain, [[1.0]] * 4, Zero(), limit=2).emitted == (0, 0),
        "sample output budget",
    )
    for bad in ([], [math.nan], [math.inf], [-math.inf], [0.0, math.nan]):
        rejects(lambda: m.verify_greedy_tree(tree, [bad]), ValueError)
    rejects(
        lambda: m.verify_stochastic_tree(tree, logits, candidate_rng, temperature=0),
        ValueError,
    )
    rejects(lambda: m.verify_greedy_tree(tree, logits, limit=0), ValueError)
    need(
        all(result[k] > 0 for k in ("full_depth", "side_paths", "root_misses", "ties")),
        "coverage",
    )
    return dict(result)


def core(m, short=False):
    return dict(
        sam=automata(m, short), draft=drafts(m, short), rollout=rollouts(m, short)
    )


def replay_check():
    from tokenizers import Tokenizer

    corpus = ROOT / "bench/real_workloads.json"
    raw = corpus.read_text()
    rows = json.loads(raw)
    need(
        not any(
            x in raw.lower() for x in ("/home/", "shahid", "astra", "dory", "<|im_")
        ),
        "private markers",
    )
    need(
        Counter(t["regime"] for t in rows)
        == dict.fromkeys(["code", "structured", "rag", "cold"], 6),
        "regimes",
    )
    results = json.loads((ROOT / "receipts/replay.json").read_text())
    need(
        results["corpus"] == hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "corpus pin",
    )
    tokenizer = Tokenizer.from_file(str(RELEASE / "tokenizer.json"))
    lookup = {(x["name"], x["arm"]): x for x in results["tasks"]}
    need(len(lookup) == len(results["tasks"]) == 120, "replay matrix")
    total = steps = 0
    for row in rows:
        need(row["reference"] not in row["prompt"], "full target in prompt")
        need(
            row["regime"] == "cold"
            or all(src.startswith("https://github.com/") for src in row["sources"])
            and row["sources"],
            "provenance",
        )
        msg = (
            "<|im_start|>user\n"
            + row["prompt"]
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        prompt = [1] + tokenizer.encode(msg, add_special_tokens=False).ids
        target = tokenizer.encode(row["reference"], add_special_tokens=False).ids + [11]
        need(len(target) <= 496, "budget changes offline exposure")
        total += len(target)
        # Rebuild from the visible prefix. No proposal sees future tokens.
        for width, tree in ((4, False), (8, False), (8, True), (12, True), (16, True)):
            obs = lookup[row["name"], ("tree" if tree else "pld") + str(width)]
            need(
                obs["prompt_tokens"] == len(prompt) and obs["tokens"] == len(target),
                "task lengths",
            )
            cursor = miss = branches = 0
            lengths = []
            while cursor < len(target):
                h = prompt + target[:cursor]
                if tree:
                    records = reference_tree(h, h, width, 8, 3, 3)
                    paths = {r[2] for r in records}
                    branches += int(len(set(r[0] for r in records)) < len(records))
                else:
                    start, match = None, 3
                    for i in range(4, len(prompt) - width + 2):
                        if prompt[i - 4 : i] != h[-4:]:
                            continue
                        n = 4
                        while n < min(12, i, len(h)) and prompt[i - n - 1] == h[-n - 1]:
                            n += 1
                        if n >= match:
                            start, match = i, n
                    paths = (
                        {()}
                        if start is None
                        else {tuple(prompt[start : start + j]) for j in range(width)}
                    )
                n = 1
                miss += int(len(paths) == 1)
                while (
                    cursor + n < len(target)
                    and tuple(target[cursor : cursor + n]) in paths
                ):
                    n += 1
                cursor += n
                steps += 1
                lengths.append(n)
            need(
                obs["commit_lengths"] == lengths
                and obs["steps"] == len(lengths)
                and obs["hits"] == len(target) - len(lengths),
                "oracle trace",
            )
            need(
                obs["bypass"] == miss
                and obs["branched"] == branches
                and obs["index_bytes"] > 0,
                "bypass/branch",
            )
            if row["regime"] == "cold":
                need(miss == len(lengths), "cold bypass")
    for g in results["summary"]:
        group = [
            r
            for r in lookup.values()
            if (r["regime"], r["arm"]) == (g["regime"], g["arm"])
        ]

        def agg(k):
            return sum(r[k] for r in group)

        n = agg("steps")
        need(
            len(group) == 6
            and g["steps"] == n
            and g["tokens"] == agg("tokens")
            and g["hits"] == agg("hits"),
            "group",
        )
        for k, v in dict(
            emitted_per_step=agg("tokens") / n,
            hits_per_step=agg("hits") / n,
            bypass_pct=100 * agg("bypass") / n,
            mean_kib=agg("index_bytes") / 6144,
            inclusive_us=agg("total_ns") / n / 1000,
            draft_us=agg("draft_ns") / n / 1000,
        ).items():
            need(math.isclose(g[k], v), "summary " + k)
    return dict(cases=len(rows), tokens=total, arm_steps=steps)


def run(args):
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=180)
    need(
        p.returncode == 0 and not p.stderr,
        "command failed " + p.stderr[-1200:] + p.stdout[-300:],
    )
    return p.stdout


def main():
    if sys.version_info[:2] != (3, 12) or not Path(sys.prefix).samefile(
        PY.parent.parent
    ):
        os.execv(
            str(PY),
            [
                str(PY),
                "-I",
                "-B",
                *(["-O"] if sys.flags.optimize else []),
                *(["-W", "error"] if "error" in sys.warnoptions else []),
                str(Path(__file__).resolve()),
            ],
        )
    files = [*ROOT.glob("*.py"), *SRC.glob("*.py"), *(ROOT / "bench").glob("*.py")]
    for path in files:
        code = path.read_text()
        compile(code, path.name, "exec")
        need(
            not any(isinstance(x, ast.Assert) for x in ast.walk(ast.parse(code))),
            "bare assert",
        )
    out = core(load_candidate((SRC / "dawg_tree.py").read_text()))
    out.update(asserts=0, python_files=len(files), replay=replay_check())
    flags = ["-I", "-B"]
    if sys.flags.optimize:
        flags.append("-O")
    if "error" in sys.warnoptions:
        flags.extend(["-W", "error"])
    for key, script in (
        ("tile", "check_tile_cpu.py"),
        ("hybrid", "check_hybrid_cpu.py"),
        ("dry", "run_gpu_bench.py"),
    ):
        result = json.loads(run([str(PY), *flags, str(SRC / script)]))
        if key == "tile":
            need(
                result == json.loads((ROOT / "receipts/tile.json").read_text()),
                "tile receipt",
            )
            result = result["oracle"]
        out[key] = result
    compile_log = run(["bash", str(SRC / "build_check.sh")])
    need(
        "RC=0" in compile_log
        and "warning" not in compile_log.lower()
        and compile_log.count(
            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
        )
        == 13,
        "compile",
    )
    out["nvcc"] = dict(rc=0, warnings=0, entries=13, spills=0)
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
