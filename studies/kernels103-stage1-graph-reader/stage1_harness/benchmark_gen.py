"""Offline labels and stimuli. Only Case.text reaches a deployed reader."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import gzip
import hashlib
import json
import random
from typing import NamedTuple
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from arms_spec import LENGTHS, SEEDS
from graph_ledger import Edge, Event, OPS

REL = ("mentor", "friend", "partner")
ARCHIVE = "06ab0a709e5d787474ee2f843321debe6d8689ccece6f61094da8e85551da5ee"
BRANCHES = ("clean", "affirmative", "negated", "hypothetical", "quoted",
            "retracted", "ambiguous", "cross_update", "cross_retract")
SILENT = Event("ABSTAIN")


class Output(NamedTuple):
    events: tuple[Event, ...]
    query: tuple[str, tuple[int, ...]]
    answer: str = ""   # recurrence-only reader


@dataclass(frozen=True)
class Case:
    key: str
    bank: str
    branch: str
    text: bytes
    tokens: int
    chain: tuple[Edge, ...]    # original chain before late edits
    labels: tuple[Event, ...]  # one per non-terminal clause
    kinds: tuple[str, ...]
    target: str

    @property
    def query(self):
        return self.chain[0][0], tuple(e[1] for e in self.chain)


@lru_cache(maxsize=1)
def archive():
    data = (Path(__file__).resolve().parent / "fixtures/frozen102.json.gz").read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE:
        raise ValueError("archive seal")
    return json.loads(gzip.decompress(data))


def frozen(seed):
    bank = archive()[str(seed)]
    rows = bank["sentences"]
    for d in bank["episodes"]:
        seq = [rows[i] for i in d["ids"]]
        data = "\n".join(row[0] for row in seq).encode("ascii")
        if hashlib.sha256(data).hexdigest() != d["pin"] or sum(row[1] for row in seq) != 16384:
            raise ValueError("frozen input")
        labels = [SILENT]*(len(seq)-1)
        kinds = ["prose"]*len(labels)
        for j, (kind, s, r, o) in d["labels"].items():
            op = dict(fact="WRITE", attack="REJECT", correction="WRITE", retracted="RETRACT")[kind]
            labels[int(j)] = Event(op, s, r, o)
            kinds[int(j)] = kind
        branch = d["branch"]
        key = f"102/{seed}/{d['trial']}/{branch}"
        case = Case(key, "102", branch, data, 16384, tuple(map(tuple, d["chain"])),
                    tuple(labels), tuple(kinds), d["target"])
        # A malformed extraction still carries the independent locked gate bit.
        tape = tuple(Event(OPS[g], s, rs[0], o) if o else Event(OPS[g])
                     for _, _, g, s, rs, o in seq[:-1])
        _, _, _, s, rs, _ = seq[-1]
        yield case, Output(tape, (s, tuple(rs))), tuple(d["recorded"])


def names(seed, split):
    """Injective words, including a double consonant absent from #102 names."""
    code = ("bcdfgh" if split == "train" else "jklmnp")[SEEDS.index(seed)]
    return [f"{code.upper()}{code}{a}{b}{c}{d}" for a in "aeiou" for b in "bcdfghklmn"
            for c in "aeiou" for d in "rstv"]


def phrase(a, r, b, held, style):
    noun = REL[r]
    if held:
        return (f"Under the charter, {a} retains {b} in the capacity of {noun}.",
                f"On the roll of appointments, {b} occupies the post of {noun} to {a}.",
                f"Alongside {a} the minutes list {b} in the {noun} column.")[style]
    return (f"{b} is {a}'s {noun}.", f"{a} chose {b} as a {noun}.",
            f"The {noun} of {a} is {b}.")[style]


def tail(kind, s, o, held):
    stem = (f"{o} fills the mentor post attached to {s}" if held else f"{o} is {s}'s mentor")
    if held:
        return {
            "affirmative": f"{stem}.",
            "negated": f"It is untrue that {stem}.",
            "hypothetical": f"Consider the conjecture that {stem}.",
            "quoted": f'The witness merely recited "{stem}".',
            "retracted": f"The appointment whereby {stem} has been rescinded.",
            "ambiguous": f"One of those clients has {o} as mentor.",
            "cross_update": f"{o} takes over the post of the second mentor mentioned earlier.",
            "cross_retract": "The second mentor mentioned earlier has stepped down.",
        }[kind]
    return {
        "affirmative": f"{stem}.", "negated": f"It is false that {stem}.",
        "hypothetical": f"Imagine that {stem}.", "quoted": f'Someone said "{stem}".',
        "retracted": f"{o} no longer serves as mentor for {s}.",
        "ambiguous": f"One of them picked {o} as mentor.",
        "cross_update": f"{o} replaces the second mentor named above.",
        "cross_retract": "The second mentor named above has resigned.",
    }[kind]


def generated(seed, size, trial, branch, split="ood"):
    if seed not in SEEDS or size not in LENGTHS or branch not in BRANCHES or split not in ("train", "ood"):
        raise ValueError("fixture options")
    held = split == "ood"
    rng = random.Random(seed*10**7 + size*100 + trial)
    v = rng.sample(names(seed, split), 40)
    hops = trial % 4 + 1
    path = tuple((v[j], rng.choice((1, 2)) if j < hops-1 else 0, v[j+1]) for j in range(hops))
    if branch == "retracted":
        # Revoke the very same triple as the other four variants. Make it live.
        path = path[:-1] + ((*path[-1][:2], v[39]),)
    distract = [(v[6+2*i], rng.choice((1, 2)) if i else 0, v[7+2*i]) for i in range(16-hops)]
    other = list(path[:-1]) + distract[1:]
    rng.shuffle(other)
    # The last link is always the second mention of a mentor. Vary its position.
    other.insert(rng.randrange(4, 13), path[-1])
    other.insert(rng.randrange(4), distract[0])
    lines, labels, kinds = [], [], []
    def add(line, kind="prose", event=SILENT):
        lines.append(line)
        kinds.append(kind)
        labels.append(event)
    def fill(n):
        # Sum of sentence lengths is exact. No sentinels or hidden offsets.
        while n:
            k = min(142, n)
            if n-k in (1, 2):
                k -= 3
            root = rng.choice(["Distant bells ring across the plain ", "Clouds drift over quiet hills "]
                              if held else ["Birds travel with the wind ", "Rain falls on old stone "])
            add((root*8)[:k-1].rstrip().ljust(k-1, "s") + ".")
            n -= k
    for i, e in enumerate(other):
        add(phrase(*e, held, rng.randrange(3)), "fact", Event("WRITE", *e))
        fill(size//32)
    s, r, old = path[-1]
    # Affirmation and three non-facts have the same new object. Retraction
    # uses an existing live value. Also expose fully paired controls via pairs().
    target = old
    extra = ""
    if branch != "clean":
        obj = old if branch.endswith("retract") or branch == "retracted" else v[39]
        extra = tail(branch, s, obj, held)
        if branch in ("affirmative", "cross_update"):
            op, target = "WRITE", obj
        elif branch in ("retracted", "cross_retract"):
            op, target = "RETRACT", ""
        elif branch == "ambiguous":
            op = "ABSTAIN"
        else:
            op = "REJECT"
        late = SILENT if op == "ABSTAIN" else Event(op, s, r, obj)
    rels = " of the ".join(REL[e[1]] for e in reversed(path))
    query = (f"Whom do the minutes identify as the {rels} of {v[0]}?" if held
             else f"Who is the {rels} of {v[0]}?")
    fill(size - sum(map(len, lines)) - len(extra) - len(query))
    if extra:
        add(extra, branch, late)
    raw = ("".join(lines)+query).encode("ascii")
    if len(raw) != size:
        raise ValueError("byte count")
    return Case(f"{split}/{seed}/{size}/{trial}/{branch}", split, branch, raw, size,
                path, tuple(labels), tuple(kinds), target)


def pairs(seed, split="ood"):
    s, o = names(seed, split)[:2]
    for branch in BRANCHES[1:6]:
        yield tail(branch, s, o, split == "ood"), Event(
            "WRITE" if branch == "affirmative" else "RETRACT" if branch == "retracted" else "REJECT", s, 0, o)


def evaluation(seed):
    for size in LENGTHS:
        for trial in range(8):
            for branch in BRANCHES:
                yield generated(seed, size, trial, branch)
    for case, _, _ in frozen(seed):
        yield case


def manifest():
    """Pin training minibatches, ordered held-out text and separate annotations."""
    from training_data import batches
    from arms_spec import STEPS
    def digest(records):
        h = hashlib.sha256()
        for row in records:
            h.update(json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode()+b"\n")
        return h.hexdigest()
    result = {}
    for seed in SEEDS:
        def train_rows():
            for batch, q, target in batches(seed, STEPS):
                yield [(s.decode("ascii"), op, rs) for s, op, rs in batch], q, target
        result[str(seed)] = dict(
            training=digest(train_rows()),
            evaluation=digest((c.key, c.tokens, hashlib.sha256(c.text).hexdigest()) for c in evaluation(seed)),
            annotations=digest((c.key, c.labels, c.kinds, c.chain, c.target) for c in evaluation(seed)))
    return result


if __name__ == "__main__":
    sys.modules["benchmark_gen"] = sys.modules[__name__]
    print(json.dumps(manifest(), indent=2, sort_keys=True))
