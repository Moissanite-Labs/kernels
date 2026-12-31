"""Pins the small ASCII byte-pair encoding subset needed by the experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records58 import *


class BPE:
    """ASCII-only standard library replay of the two cached tokenizers on our fixtures."""

    def __init__(self, m, local=False):
        self.m = m
        if local:
            t = obj(cache(m) / "tokenizer.json")["model"]
            self.pairs = {tuple(s.split()): i for i, s in enumerate(t["merges"])}
            self.v = t["vocab"]
        else:
            t = json.loads(gzip.decompress(Path("bpe.gz").read_bytes()))
            self.pairs = {tuple(s.split()): i for s, i in t["ranks"].items()}
            self.v = t["vocab"]
        self.used = set()
        self.tokens = set()
        self.regex = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[^\sa-zA-Z\d]+|\s+(?!\S)|\s+"
            if m == "smol"
            else r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\na-zA-Z0-9]?[a-zA-Z]+|\d| ?[^\sa-zA-Z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )

    @lru_cache(None)
    def encode_piece(self, s):
        a = list(s.replace(" ", "Ġ").replace("\n", "Ċ"))
        while len(a) > 1:
            rank, i = min((self.pairs.get(p, 10**9), i) for i, p in enumerate(zip(a, a[1:])))
            if rank == 10**9:
                break
            self.used.add(tuple(a[i : i + 2]))
            a[i : i + 2] = [a[i] + a[i + 1]]
        self.tokens.update(a)
        return tuple(self.v[w] for w in a)

    @lru_cache(None)
    def ids(self, s):
        check(s.isascii(), "ASCII fixtures")
        if self.m == "smol":
            pieces = [
                piece
                for seg in re.split(r"(\d)", s)
                for piece in ([seg] if seg.isdigit() else self.regex.findall(seg))
            ]
        else:
            pieces = self.regex.findall(s)
        check("".join(pieces) == s, "pretokenizer")
        return tuple(i for w in pieces for i in self.encode_piece(w))

    def encode(self, ss):
        from types import SimpleNamespace

        return [SimpleNamespace(ids=self.ids(s)) for s in ss]


def cache(m):
    info = obj("MODELS.json")["models"][m]
    return (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + info["repository"])
        / "snapshots"
        / info["revision"]
    )


@lru_cache(None)
def tokenizer():
    return BPE("instruct")


def token_hash(ss):
    h = hashlib.sha256()
    for s in ss:
        u = tokenizer().ids(s)
        h.update(struct.pack("<" + "q" * len(u), *u))
    return h.hexdigest()


def tokenizer_subset():
    """Only BPE merges selected on the fixture vocabulary can affect its replay."""
    tok = BPE("instruct", local=True)
    previous = domain()
    for bank in PARTS:
        select(bank)
        for s in SEEDS:
            for t in corpus(s) + [r[-1] for r in samples(s, bank)]:
                tok.ids(t)
    select(previous)
    return dict(
        ranks={" ".join(pair): tok.pairs[pair] for pair in sorted(tok.used)},
        vocab={v: tok.v[v] for v in sorted(tok.tokens)},
    )


if __name__ == "__main__":
    check(
        digest(cache("instruct") / "tokenizer.json")
        == obj("MODELS.json")["models"]["instruct"]["files"]["tokenizer.json"],
        "tokenizer",
    )
    Path("bpe.gz").write_bytes(
        gzip.compress(json.dumps(tokenizer_subset(), separators=(",", ":")).encode(), mtime=0)
    )
