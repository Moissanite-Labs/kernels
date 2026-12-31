"""Optional reconstruction from local Parquet sources with frozen offsets."""

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preflight import SOURCE, sha
from freeze import RES, verify


def build(stage):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    out = Path(os.environ["CORPUS_CACHE_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((RES / "overlap.json").read_text())

    def require(ok, label):
        if not ok:
            raise ValueError(label)

    def write(name, obj, digest):
        buf = (json.dumps(obj, indent=2) + "\n").encode()
        require(hashlib.sha256(buf).hexdigest() == digest, name)
        with (out / name).open("xb") as f:
            f.write(buf)

    require(sha(SOURCE / "tokenizer.json") == meta["tokenizer_sha256"], "tokenizer")
    tok = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    if stage == "calibration":
        train = Path(os.environ["WIKI_TRAIN"])
        require(sha(train) == meta["prose_sha256"], "train")
        prose = encode("\n\n".join(pq.read_table(train)["text"].to_pylist()))
        windows = []
        for w in meta["windows"]:
            if w["kind"] == "code":
                file = Path(os.environ["CODE_DIR"]) / w["file"]
                require(sha(file) == w["sha256"], w["file"])
                row = pq.read_table(file, columns=["messages"])["messages"][
                    w["row"]
                ].as_py()
                stream = encode(row[w["message"]]["content"])
            else:
                stream = prose
            j = w["offset"]
            windows.append(stream[j : j + 256])
        write("cal.json", windows, meta["cal_sha256"])
        return
    require(stage == "evaluation", "stage")
    verify()
    require(sha(out / "cal.json") == meta["cal_sha256"], "calibration")
    windows = json.loads((out / "cal.json").read_text())
    ev, prompts = {}, {}
    for k in ("wiki", "math", "arc"):
        source = Path(os.environ[k.upper() + "_TEST"])
        info = meta["tests"][k]
        require(sha(source) == info["file_sha256"], k)
        rows = pq.read_table(source).to_pylist()
        if k == "wiki":
            lines = [r["text"] for r in rows]
        elif k == "arc":
            lines = [
                r["question"] + "\n" + "\n".join(r["choices"]["text"]) for r in rows
            ]
        else:
            lines = [r["question"] + "\n" + r["answer"] for r in rows]
        ids = encode("\n\n".join(lines))
        if k == "wiki":
            ev["long"] = [ids[i : i + 512] for i in range(0, 16384, 512)]
        else:
            items = lines[:8] if k == "arc" else [r["question"] for r in rows[:8]]
            prompts[k] = [[124894] + encode(s) for s in items]
        start = info["offset"]
        ev[k] = [ids[i : i + 256] for i in range(start, start + 2048, 256)]
    write("data.json", dict(cal=windows, eval=ev, prompts=prompts), meta["data_sha256"])


if __name__ == "__main__":
    build(sys.argv[1])
