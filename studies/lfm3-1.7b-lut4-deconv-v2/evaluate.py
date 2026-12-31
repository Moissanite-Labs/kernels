"""Open test data only after selection has been frozen."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from tokenizers import Tokenizer

from choose import ARMS, ELIGIBLE
from freeze import verify
from common import (
    BASE,
    BOS,
    HERE,
    KEYS,
    OLD,
    RES,
    fingerprint,
    install,
    path,
    projections,
    read,
    run,
    save,
    slots,
    student,
    teacher,
)
from lut4 import check
from preflight import SOURCE, sha
from score import greedy, hidden, score


def frozen():
    verify()
    sel = read(RES / "selection.json")["result"]
    check(tuple(sel["arms"]) == ARMS and tuple(sel["candidates"]) == ELIGIBLE, "arms")
    check(sel["best"] == min(sel["candidates"], key=sel["candidates"].get), "selection")
    check(sel["arms"]["BEST"] == sel["arms"][sel["best"]], "winner hash")
    pins = read(HERE / "pins.json")
    for k in ("config.json", "model.safetensors", "tokenizer.json"):
        fingerprint(SOURCE / k, pins["source"][k])
    fingerprint(BASE, read(HERE / "pins.json")["base"])
    for name, row in sel["arms"].items():
        fingerprint(path(name), row["sha256"])
    fingerprint(OLD / "data.json", sel["data_sha256"])
    return sel, read(OLD / "data.json")


def overlap(data):
    tok = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))

    def grams(seq, n):
        return {seq[i : i + n] for i in range(len(seq) - n + 1)}

    def spans(lists):
        a, b = set(), set()
        for x in lists:
            a.update(grams(tuple(x if x[0] == BOS else [BOS] + x), 8))
            b.update(grams(tok.decode(x, skip_special_tokens=False), 64))
        return a, b

    check(data["cal"] == read(OLD / "cal.json"), "calibration")
    a, b = spans(data["cal"] + [sum(data["cal"], [])])
    report = {}
    for k in KEYS:
        x = data["eval"][k]
        u, v = spans(x + data["prompts"].get(k, []))
        report[k] = dict(
            windows=len(x),
            width=len(x[0]),
            common_8grams=len(a & u),
            common_64chars=len(b & v),
        )
    check(report == read(RES / "overlap.json")["splits"], "overlap")
    return report


def codes(m):
    digest = hashlib.sha256()
    mods = projections(m)
    check(len(mods) == 153, "packed count")
    for k, p in sorted(mods.items()):
        digest.update(p.packed.cpu().numpy())
    return digest.hexdigest()


def evaluation():
    sel, data = frozen()
    scans = overlap(data)
    ys = {k: torch.tensor(data["eval"][k]) for k in KEYS}
    t = teacher().cuda()
    refseq = greedy(t, data["prompts"])
    refs = {k: hidden(t, y) for k, y in ys.items()}
    del t
    torch.cuda.empty_cache()
    m = student()
    original = codes(m)
    results = {}
    for name in sel["arms"]:
        print(name)
        install(m, slots(name))
        seq = greedy(m, data["prompts"])
        arm = {}
        for k, y in ys.items():
            row = score(m.lm_head, hidden(m, y), refs[k], y, k, winner=name == "BEST")
            if k in seq:
                row.update(
                    greedy=seq[k],
                    exact16=sum(x == z for x, z in zip(seq[k], refseq[k], strict=True)),
                )
            arm[k] = row
            print(name, k, row["kl"], row.get("exact16"))
        check(codes(m) == original, "codes changed")
        results[name] = arm
        save(RES / (name + ".json"), arm)
    return dict(
        overlap=scans,
        packed=153,
        packed_sha256=original,
        identical=len(results),
        teacher=refseq,
        freeze=verify(),
        files={k: sha(RES / (k + ".json")) for k in results},
    )


if __name__ == "__main__":
    run("evaluation", evaluation)
