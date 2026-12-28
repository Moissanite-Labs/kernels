"""Check the release inventory, source hygiene and measurement formats."""

import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_python(text, path):
    tree = ast.parse(text, filename=str(path))
    loops = (ast.For, ast.AsyncFor)

    def names(target):
        return {
            node.id
            for node in ast.walk(target)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }

    for stmt in ast.walk(tree):
        loc = (path.name, getattr(stmt, "lineno", 0))
        require(not isinstance(stmt, ast.Assert), loc)
        if isinstance(stmt, ast.Call):
            func = ast.unparse(stmt.func)
            require(
                func not in ("eval", "exec", "yaml.load")
                and not func.startswith("pickle."),
                loc,
            )
            require(
                not any(
                    k.arg == "shell"
                    and not (
                        isinstance(k.value, ast.Constant) and k.value.value is False
                    )
                    for k in stmt.keywords
                ),
                loc,
            )
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            require(
                getattr(stmt, "module", None) != "pickle"
                and all(alias.name != "pickle" for alias in stmt.names),
                loc,
            )
        if isinstance(stmt, loops):
            for node in ast.walk(stmt):
                if node is not stmt and isinstance(node, loops):
                    require(
                        names(stmt.target).isdisjoint(names(node.target)),
                        (loc, node.lineno),
                    )
        if isinstance(
            stmt, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            seen = set()
            for gen in stmt.generators:
                require(seen.isdisjoint(names(gen.target)), loc)
                seen.update(names(gen.target))


def check_json(data, path):
    if isinstance(data, dict):
        require(
            {
                "state_dict",
                "model_state_dict",
                "optimizer_state_dict",
                "weights",
                "checkpoint",
                "data_offsets",
            }.isdisjoint(data),
            path,
        )
        for value in data.values():
            check_json(value, path)
    if isinstance(data, list):
        # The longest vectors are 2,048 observed positions per evaluation.
        require(len(data) <= 2048, path)
        for value in data:
            check_json(value, path)


def verify():
    entries = sorted(ROOT.rglob("*"))
    require(
        not any(p.is_symlink() or p.name == "__pycache__" for p in entries),
        "link or cache",
    )
    paths = {p.relative_to(ROOT).as_posix(): p for p in entries if p.is_file()}
    manifest = paths.pop("SHA256SUMS").read_text().splitlines()
    require(
        manifest
        == [
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + name
            for name, p in sorted(paths.items())
        ],
        "manifest mismatch",
    )
    for name, path in paths.items():
        require(
            path.suffix
            in {
                ".mib",
                ".md",
                ".py",
                ".cu",
                ".cpp",
                ".cuh",
                ".sh",
                ".json",
                ".gz",
                ".svg",
            },
            name,
        )
        raw = path.read_bytes()
        if path.suffix == ".gz":
            require(name.endswith(".csv.gz"), name)
            with gzip.open(path, "rt") as fh:
                reader = csv.reader(fh)
                require(
                    next(reader)
                    == ["t", "power", "temp", "active", "supported", "memory_mib"],
                    name,
                )
                for row in reader:
                    require(len(row) == 6 and all(float(x) >= 0 for x in row), name)
            continue
        require(
            not raw.startswith(bytes.fromhex("7f454c46")) and b"\x00" not in raw, name
        )
        text = raw.decode("utf-8")
        if path.suffix == ".py":
            check_python(text, path)
        elif path.suffix == ".json":
            check_json(json.loads(text), path)
        elif path.suffix == ".mib":
            require(0 <= int(text) < 50, name)
        elif path.suffix in {".cu", ".cpp", ".cuh"}:
            require(
                "GraphInstantiateWithFlags" not in text
                and "GraphConditional" not in text,
                name,
            )
    stages = sorted((ROOT / "results").glob("*.nvml.json"))
    notices = {json.loads(p.read_text())["disclaimer"] for p in stages}
    require(len(notices) == 1, "inconsistent disclaimer")
    notice = notices.pop()
    require(
        "Uncontrolled laptop. Board only, excluding CPU and RAM." in notice,
        "power scope",
    )
    for page in ("README.md", "RESULTS.md"):
        require(notice in paths[page].read_text(), page)
    print(f"Verified {len(paths)} files and {len(stages)} board traces.")


if __name__ == "__main__":
    verify()
