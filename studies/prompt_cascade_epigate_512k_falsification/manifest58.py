"""Portable manifest, with paths relative to the package root."""

from design48 import *
import os


def release_files():
    files = []
    for p in Path(".").rglob("*"):
        if (
            p.parts[0].startswith(".")
            or p.parts[0] in ("build", "__pycache__")
            or p.name.startswith("BRIEF_")
        ):
            continue
        if p.name in ("SHA256SUMS",) or p.suffix in (".log", ".pt", ".pyc"):
            continue
        if p.is_file():
            check(not p.is_symlink(), "symlink")
            files.append(str(p))
    return sorted(files)


def line_ok(line):
    h, name = line.split("  ", 1)
    check(
        bool(re.fullmatch("[a-f0-9]{64}", h))
        and re.fullmatch("[A-Za-z0-9._/-]+", name)
        and name == str(Path(name))
        and ".." not in Path(name).parts
        and not Path(name).is_absolute(),
        "manifest syntax",
    )
    check(digest(name) == h, "digest " + name)
    return name


def verify_manifest():
    names = [line_ok(s) for s in Path("SHA256SUMS").read_text().splitlines()]
    check(names == release_files(), "manifest coverage")
    return names


def seal():
    Path("SHA256SUMS").write_text("".join(digest(f) + "  " + f + "\n" for f in release_files()))


def no_weights():
    check(
        os.environ.get("WEIGHTS", "0") == "0" and os.environ.get("CUDA_VISIBLE_DEVICES", "") == "",
        "verification environment",
    )
    check(
        not any(
            name.split(".")[0] in ("torch", "numpy", "transformers", "tokenizers", "pynvml")
            for name in sys.modules
        ),
        "stdlib only",
    )
