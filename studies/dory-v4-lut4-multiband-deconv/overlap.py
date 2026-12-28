"""Rebuild the complete sample manifest. Count exact overlaps on the scored slices too."""

import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from corpus import build, grams, Tokenizer, source, hub, check, digest
import torch


def audit(out):
    windows, info = build()
    check(info == json.loads((out / "corpus.json").read_text()), "manifest")
    prior = json.loads((HERE / "prior.json").read_text())
    (root,) = hub.glob("models--*/snapshots/" + prior["revision"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))

    def keys(x):
        return grams(tuple(x), 8), grams(tok.decode(x, skip_special_tokens=False), 64)

    def sample(row):
        ids = tok.encode(source(row["part"])[0], add_special_tokens=False).ids
        ids = ids[row["offset"] : row["offset"] + 2048]
        check(
            digest(torch.tensor(ids).numpy().tobytes()) == row["ids_sha256"], "sample"
        )
        return keys(ids)

    legacy = sample(prior["sources"][0])
    pool = [keys(row) for row in windows.tolist()]
    res = {}
    for row in prior["sources"][1:]:
        test = sample(row)

        def counts(pair):
            return [len(x & y) for x, y in zip(pair, test, strict=True)]

        overlaps = [counts(w) for w in pool]
        check(all(v == [0, 0] for v in overlaps), "scored overlap")
        res[row["part"]] = dict(
            new_windows=len(pool),
            max_shared=list(map(max, zip(*overlaps))),
            adjacent_ref=counts(legacy),
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
