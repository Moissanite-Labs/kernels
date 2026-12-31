import torch
from tokenizers import Tokenizer
from data import check, digest, wiki, hub


def source(part):
    if part == "arc":
        import pyarrow.parquet as pq

        path = (
            hub
            / "datasets--allenai--ai2_arc/snapshots/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet"
        )
        text = "\n\n".join(
            row["question"] + "\n" + "\n".join(row["choices"]["text"])
            for row in pq.read_table(path).to_pylist()
        )
        sha = digest(path.read_bytes())
    elif part == "math":
        import pyarrow.parquet as pq

        path = (
            hub
            / "datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"
        )
        text = "\n\n".join(
            row["question"] + "\n" + row["answer"]
            for row in pq.read_table(path).to_pylist()
        )
        sha = digest(path.read_bytes())
    else:
        text, sha = wiki(part)
    return text, sha


def tokens(root, report, part, offset, n, width):
    text, sha = source(part)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = torch.tensor(
        tokenizer.encode(text, add_special_tokens=False).ids[
            offset : offset + n * width
        ]
    )
    check(ids.numel() == n * width, "source too short")
    report.setdefault("sources", []).append(
        dict(
            part=part,
            offset=offset,
            rows=n,
            width=width,
            file_sha256=sha,
            ids_sha256=digest(ids.numpy().tobytes()),
        )
    )
    return ids.view(n, width)
