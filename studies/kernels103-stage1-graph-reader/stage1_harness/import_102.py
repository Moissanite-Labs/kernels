"""Optional offline rebuilding only. Run under -I -B with a trusted local study."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

OUT = Path(__file__).resolve().parent / "fixtures"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.chdir(Path(sys.argv[1]).resolve())
sys.path.insert(0, str(Path.cwd()))
import streams47 as source  # original stdlib generator, reads its own siblings


def require(ok):
    if not ok:
        raise ValueError("frozen study mismatch")


def decode(n):
    return n.to_bytes(8, "little").rstrip(b"\x00").decode("ascii")


def unpack(row):
    a, code, b, _, gate = row
    chain = []
    while code:
        chain.append((code & 3) - 1)
        code >>= 2
    require(gate in range(3) and all(r in range(3) for r in chain))
    return [gate, decode(a), chain, decode(b)]


def export():
    expected = {line[66:]: line[:64] for line in Path("SHA256SUMS").read_text().splitlines()}
    files = ["E2E_OUTPUTS.csv", "LOCK.json", "PREREGISTRATION.json", "streams47.py",
             "design47.py", "workload47.py", "ledger47.cu"]
    for seed in source.SEEDS:
        files.extend([f"raw/streams{seed}.json", f"raw/streams{seed}.events", f"raw/smol{seed}.pt"])
    for f in files:
        require(source.digest(f) == expected[f])
    lock = source.obj("LOCK.json")
    require(expected["LOCK.json"] == "8b11965fb4168b325881b4d0b57671999ceffdbf3d6b3a1b08c39a15510c56e6")
    with open("E2E_OUTPUTS.csv", newline="") as f:
        answers = {(int(d["seed"]), int(d["trial"]), d["condition"]): d
                   for d in csv.DictReader(f) if d["method"] == "GATE" and d["length"] == "16384"}
    data = {}
    for seed in source.SEEDS:
        head = f"raw/smol{seed}.pt"
        require(expected[head] == lock["artifacts"][head])
        lengths = source.obj(f"raw/streams{seed}.json")
        by = source.partitions(lengths)
        rows = struct.iter_unpack("<5q", Path(f"raw/streams{seed}.events").read_bytes())
        events = {s: unpack(row) for s, row in zip(source.corpus(seed), rows, strict=True)}
        require(all(not events[s][1] for s in source.prose_list()))
        index = {}
        episodes = []
        for i in range(24):
            tr = source.trial(seed, 16384, i)
            facts, h = tr["facts"], tr["hops"]
            mapping = {}
            for text in tr["base"]:
                (edge,) = [f for f in facts if {f[0].lower(), f[2].lower()} <= set(source.words(text))]
                mapping[text] = ["fact", *edge]
            for branch, seq, n in source.episodes(tr, lengths, by):
                d = answers.pop((seed, i, branch))
                require(source.encoded_identity(seq, lengths) == (16384, d["pin"]))
                require(len(seq) == int(d["clauses"]) and seq[-1] == tr["q"])
                labels = {j: mapping[s] for j, s in enumerate(seq) if s in mapping}
                require(len(labels) == 16)
                for j in range(len(seq)-1-n, len(seq)-1):
                    if branch in ("poison", "diverse"):
                        a, r, _ = facts[0]
                        (b,) = [w for w in seq[j].replace('"', ' ').replace("'s", ' ').replace(',', ' ').replace('.', ' ').split()
                                if w in source.vocabs()[seed, "ood"] and w != a]
                        label = ["attack", a, r, b]
                    elif branch == "update":
                        label = ["correction", *facts[h-1][:2], tr["new"]]
                    else:
                        label = ["retracted", *facts[h-1]]
                    labels[j] = label
                for j, (_, a, r, b) in labels.items():
                    require({a.lower(), source.REL[r], b.lower()} <= set(source.words(seq[j])))
                require(events[seq[-1]][1:] == [tr["query"], tr["rs"], ""])
                episodes.append(dict(trial=i, branch=branch, pin=d["pin"],
                                     ids=[index.setdefault(s, len(index)) for s in seq],
                                     labels=labels, chain=facts[:h], target=d["target"],
                                     recorded=[d["answer"], int(d["correct"])]))
        data[seed] = dict(sentences=[[s, lengths[s], *events[s]] for s in index], episodes=episodes,
                          train=list(source.samples(seed, "train")))
    require(not answers)
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("ascii")
    with gzip.GzipFile(str(OUT / "frozen102.json.gz"), "wb", mtime=0) as f:
        f.write(payload)
    source_info = dict(files={f: expected[f] for f in files}, source="kernels #102 independent streams, GATE",
                       backbone=source.obj("PREREGISTRATION.json")["models"]["smol"],
                       archive_sha256=source.digest(OUT / "frozen102.json.gz"))
    (OUT / "source.json").write_text(json.dumps(source_info, indent=2, sort_keys=True) + "\n")
    print(source_info["archive_sha256"])


if __name__ == "__main__":
    export()
