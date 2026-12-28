import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hashlib
import json
import os

from preflight import SOURCE, sha

HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
TMP = Path(os.environ.get("LFM3_DECONV_CACHE_DIR", Path.home() / ".cache/lfm3-lut4-deconv"))
CORPUS = Path(os.environ.get("CORPUS_CACHE_DIR", TMP / "code-corpus"))
RES = Path(__file__).resolve().parent / "results"
BOS = 124894
A = Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCE


def check(v, reason):
    if not v:
        raise ValueError(reason)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


import pyarrow.parquet as pq
from tokenizers import Tokenizer


def grams(x, n):
    return {x[i : i + n] for i in range(len(x) - n + 1)}


def build():

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    def dec(x):
        return tok.decode(x, skip_special_tokens=False)

    def wiki(split):
        return next(
            (
                HUB
                / "datasets--Salesforce--wikitext/snapshots"
                / "b08601e04326c79dfdd32d625aee71d232d685c3"
                / "wikitext-2-raw-v1"
            ).glob(split + "-*.parquet")
        )

    paths = {
        "wiki": wiki("test"),
        "math": HUB
        / "datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
        "arc": HUB
        / "datasets--allenai--ai2_arc/snapshots/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet",
    }
    codefiles = sorted(CORPUS.glob("train-*.parquet"))
    sources = {
        k: {"rows": pq.ParquetFile(v).metadata.num_rows, "sha256": sha(v)}
        for k, v in dict(paths, train=wiki("train")).items()
    }
    sources["code"] = {
        "files": len(codefiles),
        "file_hashes_sha256": digest(
            "".join(f.name + sha(f) for f in codefiles).encode()
        ),
    }
    save(RES / "sources.json", sources)
    if not (A / "tokenizer.json").is_file():
        save(
            RES / "overlap.json",
            {
                "status": "BLOCKED",
                "reason": "missing tokenizer.json",
                "calibration_targets": None,
                "tests": {
                    k: {"common_8grams": None, "common_64chars": None}
                    for k in ("wiki_2k", "wiki_16k", "math", "arc")
                },
            },
        )
        sys.exit("No LFM3 tokenizer. Window and overlap counts are unknown.")
    tok = Tokenizer.from_file(str(A / "tokenizer.json"))
    check(json.loads((A / "config.json").read_text())["bos_token_id"] == BOS, "BOS")
    tests = {}
    ev = {}
    prompts = {}
    sources = {}
    for k, p in paths.items():
        rows = pq.read_table(p).to_pylist()
        if k == "wiki":
            lines = [r["text"] for r in rows]
        elif k == "arc":
            lines = [
                r["question"] + "\n" + "\n".join(r["choices"]["text"]) for r in rows
            ]
        else:
            lines = [r["question"] + "\n" + r["answer"] for r in rows]
        text = "\n\n".join(lines)
        ids = enc(text)
        if k == "wiki":
            ev["long"] = [ids[i : i + 512] for i in range(0, 16384, 512)]
        else:
            prompts[k] = [
                [BOS] + enc(s)
                for s in (
                    lines[:8] if k == "arc" else [r["question"] for r in rows[:8]]
                )
            ]
        start = 16384 if k == "wiki" else len(ids) // 4
        ev[k] = [ids[i : i + 256] for i in range(start, start + 2048, 256)]
        a, b = grams(tuple(ids), 8), grams(text, 64)
        for seq in (
            ev[k] + prompts.get(k, []) + (ev.get("long", []) if k == "wiki" else [])
        ):
            a.update(grams(tuple(seq if seq[0] == BOS else [BOS] + seq), 8))
            b.update(grams(dec(seq), 64))
        check(all(len(w) == 256 for w in ev[k]), k)
        if k == "wiki":
            check(all(len(w) == 512 for w in ev["long"]), "long")
        tests[k] = (a, b)
        sources[k] = {
            "file_sha256": sha(p),
            "tokens": len(ids),
            "offset": start,
            "ids_sha256": digest(json.dumps(ids).encode()),
        }
    prose = enc("\n\n".join(pq.read_table(wiki("train"))["text"].to_pylist()))
    seen = set()
    seen_chars = set()
    windows = []
    info = []

    def accept(x, **meta):
        if len(x) != 256:
            return False
        a = grams(tuple(x), 8)
        b = grams(dec(x), 64)
        if (
            seen.intersection(a)
            or seen_chars.intersection(b)
            or any(not (a.isdisjoint(u) and b.isdisjoint(v)) for u, v in tests.values())
        ):
            return False
        windows.append(x)
        info.append(meta)
        seen.update(a)
        seen_chars.update(b)
        return True

    def code():
        for p in codefiles:
            for j, row in enumerate(
                pq.read_table(p, columns=["split", "lang", "messages"]).to_pylist()
            ):
                if row["split"] != "train" or row["lang"] not in {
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
                }:
                    continue
                for i, m in enumerate(row["messages"]):
                    s = m["content"] or ""
                    if m["role"] != "tool" or len(s) < 950 or s.count("\n") < 10:
                        continue
                    ids = enc(s)
                    off = (len(ids) - 256) // 2
                    if ".git/" in dec(ids[off : off + 256]):
                        continue
                    if off >= 0 and accept(
                        ids[off : off + 256],
                        kind="code",
                        lang=row["lang"],
                        file=p.name,
                        sha256=sha(p),
                        row=j,
                        message=i,
                        offset=off,
                    ):
                        yield True
                        break
                else:
                    continue
                break

    stream = code()
    for i in range(48):
        pos = int((len(prose) - 8192) * (i + 0.5) / 48)
        check(
            any(
                accept(prose[j : j + 256], kind="prose", offset=j)
                for j in range(pos, pos + 8192, 256)
            ),
            "prose",
        )
        if i % 3 == 2:
            next(stream)
    flat = [token for window in windows for token in window]
    a, b = grams(tuple(flat), 8), grams(dec(flat), 64)
    for w in windows:
        a.update(grams(tuple([BOS] + w), 8))
        b.update(grams(dec(w), 64))
    for k, (u, v) in tests.items():
        sources[k].update(common_8grams=len(a & u), common_64chars=len(b & v))
        check(not (a & u or b & v), k)
    # Both Wiki slices are subsets of the full scan. Record each evaluated subset separately.
    splits = {}
    for k, seqs in ev.items():
        u, v = set(), set()
        for seq in seqs + prompts.get(k, []):
            u.update(grams(tuple(seq if seq[0] == BOS else [BOS] + seq), 8))
            v.update(grams(dec(seq), 64))
        splits[k] = dict(
            windows=len(seqs),
            width=len(seqs[0]),
            common_8grams=len(a & u),
            common_64chars=len(b & v),
        )
        check(not (a & u or b & v), k)
    data = {"cal": windows, "eval": ev, "prompts": prompts}
    TMP.mkdir(mode=0o700, parents=True, exist_ok=True)
    save(TMP / "data.json", data)
    save(TMP / "cal.json", windows)
    report = {
        "status": "verified",
        "splits": splits,
        "cal_sha256": sha(TMP / "cal.json"),
        "tokenizer_sha256": sha(A / "tokenizer.json"),
        "data_sha256": sha(TMP / "data.json"),
        "prose_sha256": sha(wiki("train")),
        "tokens": len(flat),
        "tests": sources,
        "windows": info,
    }
    save(RES / "overlap.json", report)
    print(sources, len(flat))


if __name__ == "__main__":
    build()
