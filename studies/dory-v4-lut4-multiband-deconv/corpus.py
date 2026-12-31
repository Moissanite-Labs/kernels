"""Prepare nested blocks and independent validation folds offline, using the test sources solely as a duplicate filter."""

from pathlib import Path
import json, os, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
from tokenizers import Tokenizer
import pyarrow.parquet as pq
from textdata import source
from data import hub, check, digest, save


def grams(seq, n):
    return {seq[i : i + n] for i in range(len(seq) - n + 1)}


def build():
    prior = json.loads((HERE / "prior.json").read_text())
    (root,) = hub.glob("models--*/snapshots/" + prior["revision"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    tests = {}
    for row in prior["sources"][1:]:
        text, sha = source(row["part"])
        check(sha == row["file_sha256"], "test file")
        ids = encode(text)
        tests[row["part"]] = (len(ids), grams(tuple(ids), 8), grams(text, 64))
    train, sha = source("train")
    check(sha == prior["sources"][0]["file_sha256"], "wiki")
    wiki = encode(train)
    del train
    report = dict(
        wiki_length=len(wiki),
        wiki_sha256=sha,
        tests={
            k: dict(tokens=n, common_8grams=0, common_64chars=0)
            for k, (n, _, _) in tests.items()
        },
        windows=[],
    )
    seen = set()

    def accept(ids, **meta):
        if len(ids) != 256:
            return False
        a = grams(tuple(ids), 8)
        b = grams(tok.decode(ids, skip_special_tokens=False), 64)
        if not seen.isdisjoint(a):
            return False
        for _, tokens, chars in tests.values():
            if not tokens.isdisjoint(a) or not chars.isdisjoint(b):
                return False
        seen.update(a)
        report["windows"].append(
            dict(**meta, sha256=digest(torch.tensor(ids).numpy().tobytes()))
        )
        return True

    def code():
        langs = {
            "python",
            "go",
            "rust",
            "java",
            "ts",
            "c",
            "cpp",
            "csharp",
            "ruby",
            "bash",
        }
        files = sorted(
            (Path(os.environ.get("DORY_CODE_CORPUS", "code_corpus/data"))).glob(
                "train-*.parquet"
            )
        )
        for p in files:
            columns = ["split", "lang", "task", "messages", "source_trajectory_id"]
            for j, row in enumerate(pq.read_table(p, columns=columns).to_pylist()):
                if row["split"] != "train" or row["lang"] not in langs:
                    continue
                for i, m in enumerate(row["messages"]):
                    s = m["content"] or ""
                    if m["role"] != "tool" or len(s) < 950 or s.count("\n") < 10:
                        continue
                    ids = encode(s)
                    offset = max(0, (len(ids) - 256) // 2)
                    if accept(
                        ids[offset : offset + 256],
                        kind="code",
                        lang=row["lang"],
                        file=p.name,
                        file_sha256=digest(p.read_bytes()),
                        row=j,
                        message=i,
                        offset=offset,
                    ):
                        yield ids[offset : offset + 256]
                        break
                else:
                    continue
                break

    stream = code()
    windows = []
    for i in range(32):
        start = int((len(wiki) - 4096) * i / 31)
        for j in range(start, start + 4096, 256):
            if accept(wiki[j : j + 256], kind="wiki", offset=j):
                windows.extend((wiki[j : j + 256], next(stream)))
                break
        else:
            raise ValueError("wiki interval")
    check(
        digest(torch.tensor(windows).numpy().tobytes())
        == json.loads((HERE / "controls.json").read_text())["mixed_hash"],
        "reference mix",
    )
    for i in range(48):
        # Stagger fresh windows between the old anchor locations.
        fraction = (i + 0.5) / 32 if i < 32 else (i - 32 + 0.25) / 16
        start = int((len(wiki) - 4096) * fraction)
        for j in range(start, start + 4096, 256):
            if accept(wiki[j : j + 256], kind="wiki", offset=j):
                windows.append(wiki[j : j + 256])
                break
        else:
            raise ValueError("extra prose interval")
    windows.extend(next(stream) for _ in range(16))
    blocks = {k: [] for k in ("P", "M", "holdout", "p2", "m2")}
    for b in range(8):
        p, m = [], []
        for i in range(4 * b, 4 * b + 4):
            p.extend([2 * i, 64 + i])
            m.extend([2 * i, 64 + i if i % 2 == 0 else 2 * i + 1])
        blocks["P"].extend(p)
        blocks["M"].extend(m)
        pos = 3 if b % 4 == 1 else 0
        blocks["p2"].append(p[pos])
        blocks["m2"].append(m[pos])
        blocks["holdout"].extend([96 + 2 * b, 97 + 2 * b, 112 + 2 * b, 113 + 2 * b])
    report["indices"] = blocks
    result = torch.tensor(windows)
    check(result.shape == (128, 256), "calibration shape")
    legacy = wiki[32768 : 32768 + 2048]
    report["legacy_overlap"] = {
        k: [
            len(t.intersection(grams(tuple(legacy), 8))),
            len(
                c.intersection(grams(tok.decode(legacy, skip_special_tokens=False), 64))
            ),
        ]
        for k, (_, t, c) in tests.items()
    }
    for k, (_, t, c) in tests.items():
        for ids in windows:
            check(
                t.isdisjoint(grams(tuple(ids), 8))
                and c.isdisjoint(grams(tok.decode(ids, skip_special_tokens=False), 64)),
                "overlap " + k,
            )
    report["sha256"] = digest(result.numpy().tobytes())
    return result, report


if __name__ == "__main__":
    _, info = build()
    save(sys.argv[1], info)
    print(info["sha256"], info["wiki_length"], info["tests"])
