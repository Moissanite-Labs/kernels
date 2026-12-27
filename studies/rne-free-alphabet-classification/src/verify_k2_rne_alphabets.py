#!/usr/bin/env python3
"""Exact verifier for the K2 study of ties-to-even serial addition.

Shares no code with the generator and uses other algorithms. Integers and fractions only.
With no arguments it checks the whole bundle and prints one JSON report. With --fault-test it plants faults
and prints which check caught each one. Both modes only read. Only --emit-verdict writes, and only the verdict file.
All three modes run the source guard on this file and on the generator before anything else is computed.

Offsets count units of the last place below a power of two. Offsets at most zero are exact, positive ones must be
even, and ties go to a multiple of four. Words are in execution order.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import itertools
import json
import os
import re
import stat
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

LEAN_TREE_SHA256 = "76315fb1ea7c4c47468c2e2e72616c23fda9ed6504bf19aec124b9cb481dfb7f"
RECEIPT_SHA256 = "228354c75a3d2715f540c3a2db0d94bbc83c28dca7153bb5e91d0dec31b96045"
PROVENANCE_SHA256 = "03f2078ad65a1ddd0d70910dc78ec2d4c8abad4fe3ae4586f05595320111c508"

ROOT = Path(__file__).resolve().parent.parent
VERDICT_NAME = "data/k2_verdict.json"
TOP = 20
FULL = 128
DUAL = 14
PAIRS = 32


class VerifyError(Exception):
    def __init__(self, kind: str, message: str = "") -> None:
        super().__init__(kind + ": " + message)
        self.kind = kind
        self.message = message


def require(cond: bool, kind: str, message: str = "") -> None:
    if not cond:
        raise VerifyError(kind, message)


# ------------------------------------------------------------------ strict JSON


def no_float(token: str) -> None:
    raise VerifyError("JSON_FLOAT", token[:40])


def no_constant(token: str) -> None:
    raise VerifyError("JSON_CONSTANT", token[:40])


def unique_pairs(pairs: list) -> dict:
    out: dict = {}
    for key, value in pairs:
        require(key not in out, "JSON_DUPLICATE_KEY", key[:40])
        out[key] = value
    return out


def parse_json(raw: Any) -> Any:
    require(b"\r" not in raw and raw.endswith(b"\n"), "JSON_LINE_END")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_pairs, parse_float=no_float,
                          parse_constant=no_constant)
    except ValueError:
        raise VerifyError("JSON_SYNTAX") from None
    except RecursionError:
        raise VerifyError("JSON_DEPTH") from None


def compact(payload: Any) -> Any:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def pretty(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, indent=1, allow_nan=False) + "\n"


def same(a: Any, b: Any) -> bool:
    """Equality that keeps true apart from 1."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def shaped(obj: Any, spec: Any) -> bool:
    """Exact types and key sets. A dict or a one-item list in spec describes the parts, anything else is a type."""
    if isinstance(spec, dict):
        return isinstance(obj, dict) and obj.keys() == spec.keys() and all(shaped(obj[k], spec[k]) for k in spec)
    if isinstance(spec, list):
        return isinstance(obj, list) and all(shaped(x, spec[0]) for x in obj)
    return type(obj) is spec


def keys_are(obj: Any, names: str, kind: str) -> None:
    require(isinstance(obj, dict) and set(obj) == set(names.split()), kind, "unexpected keys")


def sha(raw: Any) -> str:
    return hashlib.sha256(raw).hexdigest()


def mod(a: int, m: int) -> int:
    return divmod(a, m)[1]


# ----------------------------------------------------------------- source guard

NODES = frozenset((
    "Add", "And", "AnnAssign", "Assign", "Attribute", "AugAssign", "BinOp", "BitAnd", "BitOr", "BitXor", "BoolOp",
    "Break", "Call", "ClassDef", "Compare", "Constant", "Continue", "Dict", "DictComp", "Eq", "ExceptHandler", "Expr",
    "FloorDiv", "For", "FunctionDef", "GeneratorExp", "Gt", "GtE", "If", "IfExp", "Import", "ImportFrom", "In",
    "Invert", "Is", "IsNot", "LShift", "Lambda", "List", "ListComp", "Load", "Lt", "LtE", "Module", "Mult", "Name",
    "Not", "NotEq", "NotIn", "Or", "Pass", "RShift", "Raise", "Return", "Set", "SetComp", "Slice", "Store", "Sub",
    "Subscript", "Try", "Tuple", "USub", "UnaryOp", "While", "With", "alias", "arg", "arguments", "comprehension",
    "keyword", "withitem",
))
GUARD = {
    "generate_k2_witnesses.py": {
        "imports": (
            "__future__.annotations", "itertools", "json", "os", "pathlib.Path", "stat", "sys",
        ),
        "builtins": frozenset((
            "Exception", "FileNotFoundError", "OSError", "SystemExit", "__file__", "__name__", "abs", "all", "any",
            "bool", "bytearray", "bytes", "dict", "divmod", "enumerate", "int", "len", "list", "max", "min", "range",
            "set", "sorted", "str", "sum", "tuple", "type", "zip",
        )),
        "attrs": frozenset((
            "__name__", "add", "append", "bit_length", "encode", "get", "hex", "items", "itertools.combinations",
            "joinpath", "json.dumps", "open", "os.getpid", "os.lstat", "os.replace", "os.unlink", "parent", "replace",
            "resolve", "rglob", "setdefault", "sort", "st_dev", "st_ino", "st_mode", "st_nlink", "stat.S_ISDIR",
            "stat.S_ISREG", "sys.stdout", "to_bytes", "values", "write",
        )),
        "writers": ("store",),
    },
    "verify_k2_rne_alphabets.py": {
        "imports": (
            "__future__.annotations", "argparse", "ast", "copy", "counterfactual_harness.grade_verdict",
            "counterfactual_harness.parse_strict_json", "fractions.Fraction", "hashlib", "itertools", "json", "os",
            "pathlib.Path", "re", "stat", "sys", "typing.Any",
        ),
        "builtins": frozenset((
            "Exception", "FileNotFoundError", "OSError", "RecursionError", "SyntaxError", "SystemExit",
            "UnicodeDecodeError", "ValueError", "__file__", "__name__", "abs", "all", "bin", "bool", "callable",
            "dict", "divmod", "enumerate", "frozenset", "int", "isinstance", "len", "list", "max", "min", "range",
            "reversed", "set", "sorted", "str", "sum", "super", "tuple", "type", "zip",
        )),
        "attrs": frozenset((
            "__init__", "__name__", "add", "add_argument", "add_mutually_exclusive_group", "append", "arg",
            "argparse.ArgumentParser", "args", "asname", "ast.Attribute", "ast.Call", "ast.ClassDef", "ast.Constant",
            "ast.ExceptHandler", "ast.FunctionDef", "ast.Import", "ast.ImportFrom", "ast.Load", "ast.Module",
            "ast.Name", "ast.arg", "ast.iter_child_nodes", "ast.keyword", "ast.parse", "ast.walk", "attr",
            "bit_count", "bit_length", "copy.deepcopy", "count", "ctx", "decode", "decorator_list", "emit_verdict",
            "encode", "endswith", "fault_test", "find", "func", "get", "group", "hashlib.sha256", "hex", "hexdigest",
            "id", "index", "insert", "items", "itertools.combinations", "itertools.product", "join", "joinpath",
            "json.dumps", "json.loads", "keys", "keywords", "kind", "level", "lower", "message", "module", "name",
            "names", "open", "os.getpid", "os.listdir", "os.lstat", "os.replace", "os.unlink", "parent", "parents",
            "parse_args", "pop", "re.findall", "re.fullmatch", "re.sub", "read_bytes", "replace", "resolve",
            "setdefault", "split", "st_dev", "st_ino", "st_mode", "st_nlink", "startswith", "stat.S_IFCHR",
            "stat.S_IFDIR", "stat.S_IFIFO", "stat.S_IFLNK", "stat.S_IFREG", "stat.S_IFSOCK", "stat.S_IMODE",
            "stat.S_ISDIR", "stat.S_ISLNK", "stat.S_ISREG", "strip", "sys.dont_write_bytecode", "sys.path",
            "sys.stdout", "to_bytes", "update", "upper", "value", "values", "write",
        )),
        "writers": ("write_verdict",),
    },
}
PYTHON_BUILTINS = frozenset((
    "abs aiter all anext any ascii bin bool breakpoint bytearray bytes callable chr classmethod compile complex "
    "copyright credits delattr dict dir divmod enumerate eval exec exit filter float format frozenset getattr "
    "globals hasattr hash help hex id input int isinstance issubclass iter len license list locals map max "
    "memoryview min next object oct open ord pow print property quit range repr reversed round set setattr slice "
    "sorted staticmethod str sum super tuple type vars zip"
).split())
SCORE_WORDS = ("verdict", "decoy", "equivariance", "real_score", "base_score", "perturbed_scores", "control_score",
               "positive_control", "frame_parity", "slices")


def guard_source(name: str, text: str) -> dict:
    """Closed-world check of one source file. Anything not listed above is refused."""
    rules = GUARD[name]
    try:
        tree = ast.parse(text)
    except SyntaxError:
        raise VerifyError("GUARD_SYNTAX", name) from None
    parent: dict = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    bound = set()
    imports = []
    for node in ast.walk(tree):
        kind = type(node).__name__
        require(kind not in ("Div", "Pow", "Mod"), "GUARD_OPERATOR", kind)
        require(kind in NODES, "GUARD_NODE", kind)
        if isinstance(node, ast.Constant):
            require(type(node.value).__name__ in ("str", "int", "bool", "bytes", "NoneType"), "GUARD_CONSTANT")
        if isinstance(node, ast.keyword):
            require(node.arg is not None, "GUARD_NODE", "double star")
        if isinstance(node, ast.Import):
            for item in node.names:
                require(item.asname is None, "GUARD_IMPORT", "alias")
                imports.append(item.name)
                bound.add(item.name)
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                require(item.asname is None and node.level == 0, "GUARD_IMPORT", "alias")
                imports.append(str(node.module) + "." + item.name)
                bound.add(item.name)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            require(not node.decorator_list, "GUARD_NODE", "decorator")
            bound.add(node.name)
        if isinstance(node, ast.arg):
            bound.add(node.arg)
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        if isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    require(sorted(imports) == sorted(rules["imports"]), "GUARD_IMPORT", "imports differ")
    require(not bound & PYTHON_BUILTINS, "GUARD_SHADOW", "a builtin name is rebound")
    modules = {i.split(".")[0] for i in rules["imports"]}
    writes = 0

    def in_writer(node: Any) -> bool:
        while not isinstance(node, (ast.FunctionDef, ast.Module)):
            node = parent[node]
        return isinstance(node, ast.FunctionDef) and node.name in rules["writers"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            require(node.id in bound or node.id in rules["builtins"], "GUARD_NAME", node.id)
            if node.id in modules:
                up = parent[node]
                require(isinstance(up, ast.Attribute), "GUARD_MODULE", node.id)
                require(node.id + "." + up.attr in rules["attrs"], "GUARD_ATTRIBUTE", node.id + "." + up.attr)
        if isinstance(node, ast.Attribute):
            base = node.value
            from_module = isinstance(base, ast.Name) and base.id in modules
            require(from_module or node.attr in rules["attrs"], "GUARD_ATTRIBUTE", node.attr)
            call = parent[node]
            args = call.args if isinstance(call, ast.Call) and call.func is node and not call.keywords else []
            if node.attr == "open":
                # The only way to open a file for writing is exclusive creation of a new name.
                writes += 1
                fresh = len(args) == 1 and isinstance(args[0], ast.Constant) and args[0].value == "xb"
                require(fresh and in_writer(node), "GUARD_WRITE")
            if node.attr == "write":
                console = isinstance(base, ast.Attribute) and base.attr == "stdout"
                require(console or in_writer(node), "GUARD_WRITE")
            if node.attr == "unlink" or (from_module and node.attr == "replace"):
                require(in_writer(node), "GUARD_WRITE")
            elif node.attr == "replace":
                # Text replacement takes two or three arguments. A path rename takes one.
                require(len(args) > 1, "GUARD_WRITE")
            if node.attr == "loads":
                call = parent[node]
                hooks = {k.arg: k.value.id for k in call.keywords if isinstance(k.value, ast.Name)}
                require(hooks == {"object_pairs_hook": "unique_pairs", "parse_float": "no_float",
                                  "parse_constant": "no_constant"}, "GUARD_JSON")
    require(writes == 1, "GUARD_WRITE", "exactly one opening for writing is expected")
    return {"imports": len(imports), "write_calls": writes}


def check_generator_scope(text: str) -> dict:
    """The generator writes raw witnesses and may not name the verdict or any gate field."""
    for word in SCORE_WORDS:
        require(word not in text.lower(), "GENERATOR_WRITES_SCORES", word)
    return {"score_words": 0}


# ------------------------------------------------------------ files and digests

DATA_FILES = (
    "k2_classification.json", "k2_double_family.json", "k2_fp32_controls.json", "k2_lean_axioms_receipt.txt",
    "k2_m1max_fp32_witness.json", "k2_mixed_pairs.json", "k2_provenance.json", "k2_verdict.json",
)
LEAN_MODULES = (
    "Bridge", "Complete", "Count", "Decode", "Downward", "DownwardChain", "DownwardConverse", "DownwardMain",
    "DownwardSparse", "Fiber", "Lengths", "LocalLarge", "LocalSmall", "LocalState", "Mixed", "OddDouble", "Patterns",
    "ResidueClasses", "Series", "Signed", "SmallLetters", "Transfer", "Upward", "Window",
)
VENDOR_SHA256 = {
    "LICENSE": "08170992e0525ef66b8f9135cc81427ca0b667ef0ebb0f5ed34f40c31a36baf8",
    "__init__.py": "2595cdbd941fa1d191ee408e3d1a85e3c1916f6dc08dd6f894b22b9a0621dbb1",
    "__main__.py": "02b98e10eb345412a62def3e9b692e7f9a5f7079005effec5a3db986ec359e80",
    "atif.py": "1ed7386066b97f5e9137e5a5c0bb073a75501dd6a8e3e35ef787303735bf64b0",
    "cli.py": "7facbedfaaf050adfc26129c6268b046e8e275eca8d79ec8a1de047b70eaed5d",
    "core.py": "4180e2d0267758d22a83051a373b785301ee77bf2fc3257d3facc8a05e45cb8a",
    "gates.py": "d80f751180467fa43bb89ee1080bf32c1f3198518365894905f0d67e28bf011d",
    "perturb.py": "ea345c7cc5b16719ea3a7470338837628a5e7f47f495127bb8523c63ec1d3604",
    "prereq_dag.py": "af7e21443e2cc61d67271412d86a58e415d3f4695e84e37a929a6b27444b5bcd",
    "py.typed": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "sandbox.py": "20872ac1261791eaa412466b9e80b46da4608bf46b1d1c4f946d568a43f1fbfb",
    "selftest.py": "b8ed24f13f413e733971c776adba28dffe84902250488cf65973af8bf7f5b18a",
}
FILES = tuple(sorted(
    ["README.md", "THEOREM_AND_PROOFS.md", "r4.sh", "hardware/k2_m1max_runner.mm", "hardware/serial.cu",
     "hardware/serial.metal", "src/generate_k2_witnesses.py", "src/verify_k2_rne_alphabets.py",
     "lean/CheckSignatures.lean", "lean/RneFreeAlphabet.lean", "lean/VerifyAxioms.lean", "lean/lake-manifest.json",
     "lean/lakefile.toml", "lean/lean-toolchain"]
    + ["data/" + n for n in DATA_FILES]
    + ["lean/RneFreeAlphabet/" + n + ".lean" for n in LEAN_MODULES]
    + ["vendor/counterfactual_harness/" + n for n in VENDOR_SHA256]
))


def scan_tree(root: Path) -> list:
    """Name and mode of everything below root, from lstat alone. Nothing is opened here."""
    out = []
    todo = [""]
    for folder in todo:
        for name in os.listdir(root.joinpath(folder)):
            path = folder + "/" + name if folder else name
            mode = os.lstat(root.joinpath(path)).st_mode
            out.append((path, mode))
            if stat.S_ISDIR(mode):
                todo.append(path)
    return sorted(out)


def validate_tree(entries: list, optional: tuple = ()) -> dict:
    """Only plain files and folders, and exactly the expected ones."""
    names = {path for path, _ in entries}
    for path, mode in entries:
        require(stat.S_ISREG(mode) or stat.S_ISDIR(mode), "TREE_NOT_REGULAR", path)
    require("SHA256SUMS" in names or "SHA256SUMS" in optional, "TREE_NO_MANIFEST")
    wanted = set(FILES) | {"SHA256SUMS"}
    folders = {str(p) for name in FILES for p in Path(name).parents} - {"."}
    files = {path for path, mode in entries if stat.S_ISREG(mode)}
    require(not files - wanted, "TREE_EXTRA_FILE", " ".join(sorted(files - wanted)))
    missing = wanted - files - set(optional)
    require(not missing, "TREE_MISSING_FILE", " ".join(sorted(missing)))
    require({path for path, mode in entries if stat.S_ISDIR(mode)} == folders, "TREE_FOLDERS")
    modes = {path: mode for path, mode in entries}
    require("r4.sh" in optional or stat.S_IMODE(modes["r4.sh"]) & 0o111 != 0, "TREE_SCRIPT_MODE", "not executable")
    return {"files": len(files), "folders": len(folders)}


def validate_manifest(raw: Any, digests: dict) -> dict:
    """SHA256SUMS names every other file once, in byte order, with its digest."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise VerifyError("MANIFEST_ENCODING") from None
    require(text.endswith("\n") and "\r" not in text, "MANIFEST_LINE")
    rows = []
    for line in text[:-1].split("\n"):
        require(re.fullmatch("[0-9a-f]{64}  [A-Za-z0-9_][A-Za-z0-9_./-]*", line) is not None, "MANIFEST_LINE")
        rows.append((line[66:], line[:64]))
    names = [name for name, _ in rows]
    require(len(set(names)) == len(names), "MANIFEST_DUPLICATE")
    require(names == sorted(names), "MANIFEST_ORDER")
    require(set(names) == set(digests), "MANIFEST_FILE_SET")
    for name, digest in rows:
        require(digests[name] == digest, "MANIFEST_DIGEST", name)
    return {"entries": len(rows)}


def validate_vendor(digests: dict) -> dict:
    prefix = "vendor/counterfactual_harness/"
    got = {n[len(prefix):]: d for n, d in digests.items() if n.startswith(prefix)}
    require(got == VENDOR_SHA256, "VENDOR_DIGEST")
    return {"files": len(got)}


def validate_text(name: str, raw: Any) -> dict:
    """No host path, no carriage return, valid UTF-8, no em dash."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise VerifyError("TEXT_ENCODING", name) from None
    require("\r" not in text and (text == "" or text.endswith("\n")), "TEXT_LINE_END", name)
    cut = "/"
    for word in (cut + "Users" + cut, cut + "home" + cut, "." + "her" + "mes", "TASK" + "_SPEC", "k2_" + "build"):
        require(word not in text, "TEXT_HOST_PATH", name)
    require("\u2014" not in text, "TEXT_EM_DASH", name)
    return {"bytes": len(raw)}


CITED = (
    "10.5281/zenodo.25244220", "2610.16790", "2610.10819", "0808.3112", "Popkov", "Mikaitis", "Cassaigne", "Kapre",
    "Kadric", "Demmel", "Huffman", "Even", "Doroshenko",
    "Information bounds and exact indices for ordered floating-point addition",
    "Logit Leakage through Floating-Point Bias Addition",
    "Analysis and Detection of Stagnation in Floating-Point Summation",
    "On the decidability of semigroup freeness",
)


def validate_prose(text: str) -> dict:
    for word in CITED:
        require(word in text, "PROSE_CITATION", word)
    for word in ("611", "2,749", "858", "1856333674626772700391800852182968", "1,024", "not measured", "not executed"):
        require(word in text, "PROSE_FACT", word)
    return {"citations": len(CITED)}


# ---------------------------------------------------------------- Lean as text

LEAN_BANNED = frozenset((
    "sorry sorryAx admit axiom Classical choice native_decide ofReduceBool unsafe partial opaque implemented_by "
    "implementedBy extern export Float set_option macro macro_rules elab elab_rules syntax notation run_cmd "
    "initialize builtin_initialize csimp simproc include_str default_instance Lean Mathlib Std Batteries"
).split())
LAKEFILE = (
    'name = "rne_free_alphabet"', 'version = "0.1.0"', 'defaultTargets = ["RneFreeAlphabet"]',
    'moreLeanArgs = ["-DwarningAsError=true"]', "[leanOptions]", "autoImplicit = false", "[[lean_lib]]",
    'name = "RneFreeAlphabet"', 'moreLeanArgs = ["-DwarningAsError=true"]', "[[lean_lib]]", 'name = "Audit"',
    'roots = ["VerifyAxioms", "CheckSignatures"]', 'moreLeanArgs = ["-DwarningAsError=true"]',
)
LAKE_MANIFEST = {"version": "1.3.0", "packagesDir": ".lake/packages", "packages": [], "name": "rne_free_alphabet",
                 "lakeDir": ".lake", "fixedToolchain": False}
THEOREMS = 260


def strip_comments(text: str) -> str:
    """A block comment separates tokens in Lean, so it leaves a space behind."""
    out = []
    i = depth = 0
    while i < len(text):
        two = text[i:i + 2]
        if two == "/-":
            depth += 1
            i += 2
        elif two == "-/" and depth:
            depth -= 1
            i += 2
            out += [] if depth else [" "]
        elif depth:
            i += 1
        elif two == "--":
            while i < len(text) and text[i] != "\n":
                i += 1
        else:
            out.append(text[i])
            i += 1
    require(depth == 0, "LEAN_COMMENT")
    return "".join(out)


def validate_lean_file(name: str, text: str, order: list) -> dict:
    """One library file, the umbrella file or VerifyAxioms.lean."""
    code = strip_comments(text)
    require("\u00ab" not in code and '"' not in code, "LEAN_TOKEN", name)
    for word in re.findall("[A-Za-z_][A-Za-z0-9_]*", code):
        require(word not in LEAN_BANNED, "LEAN_TOKEN", name + " " + word)
    for word in ("#eval", "#exit", "#reduce"):
        require(word not in code, "LEAN_TOKEN", name + " " + word)
    lines = [line.strip() for line in code.split("\n") if line.strip()]
    imports = [line for line in lines if line.startswith("import")]
    rest = [line for line in lines if not line.startswith("import")]
    library = ["import RneFreeAlphabet." + n for n in LEAN_MODULES]
    if name == "VerifyAxioms.lean":
        require(imports == ["import RneFreeAlphabet"], "LEAN_IMPORT", name)
        require(rest == ["#print axioms " + n for n in order], "LEAN_AXIOM_ORDER")
    elif name == "RneFreeAlphabet.lean":
        require(sorted(imports) == library and not rest, "LEAN_IMPORT", name)
    else:
        require(all(line in library or line == "import Init" for line in imports), "LEAN_IMPORT", name)
        require("#print" not in code, "LEAN_TOKEN", name)
    return {"lines": len(lines)}


def validate_lakefile(text: str) -> dict:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    require(lines.count("autoImplicit = false") == 1, "LEAN_AUTO_IMPLICIT")
    require(lines.count('moreLeanArgs = ["-DwarningAsError=true"]') == 3, "LEAN_WARNINGS")
    require(lines == list(LAKEFILE), "LEAN_CONFIG")
    return {"targets": 2}


def validate_receipt(text: str) -> dict:
    """Output of VerifyAxioms.lean plus the exit line of the kernel replay."""
    tail = "leanchecker_fresh_exit=0\n"
    require(text.endswith("\n" + tail), "RECEIPT_EXIT_LINE")
    joined = re.sub(r"\n +", " ", text[:-len(tail)])
    names = []
    sets: dict = {}
    for line in joined[:-1].split("\n"):
        hit = re.fullmatch(r"'([^ ]+)' (?:depends on axioms: \[([^\[\]]*)\]|does not depend on any axioms)", line)
        require(hit is not None, "RECEIPT_LINE")
        used = hit.group(2) or ""
        require(all(a in ("propext", "Quot.sound", "") for a in used.split(", ")), "RECEIPT_AXIOM", used)
        names.append(hit.group(1))
        sets[used or "none"] = sets.get(used or "none", 0) + 1
    require(len(names) == THEOREMS and len(set(names)) == THEOREMS, "RECEIPT_COUNT")
    return {"theorems": len(names), "axiom_sets": sets, "names": names}


def validate_lean_tree(blobs: dict) -> dict:
    lines = [sha(blobs[n]) + "  " + n + "\n" for n in sorted(blobs) if n.startswith("lean/")]
    require(sha("".join(lines).encode("ascii")) == LEAN_TREE_SHA256, "LEAN_PIN", "a Lean file changed")
    return {"files": len(lines), "sha256": LEAN_TREE_SHA256}


def validate_lean(blobs: dict) -> dict:
    receipt = blobs["data/k2_lean_axioms_receipt.txt"]
    report = validate_receipt(receipt.decode("utf-8"))
    order = report["names"]
    library = ["RneFreeAlphabet/" + n + ".lean" for n in LEAN_MODULES]
    for name in ["VerifyAxioms.lean", "RneFreeAlphabet.lean"] + library:
        validate_lean_file(name, blobs["lean/" + name].decode("utf-8"), order)
    validate_lakefile(blobs["lean/lakefile.toml"].decode("utf-8"))
    require(blobs["lean/lean-toolchain"] == b"leanprover/lean4:v4.36.0\n", "LEAN_TOOLCHAIN")
    require(same(parse_json(blobs["lean/lake-manifest.json"]), LAKE_MANIFEST), "LEAN_PACKAGES")
    require(sha(receipt) == RECEIPT_SHA256, "RECEIPT_PIN")
    return {"modules": len(LEAN_MODULES), "theorems": len(order), "axiom_sets": report["axiom_sets"],
            "tree": validate_lean_tree(blobs)}


# ---------------------------------------------------------- the rounding model


def land(y: int) -> int:
    """Round to the grid: exact up to zero, then the nearest even offset, ties to a multiple of four."""
    if y <= 0:
        return y
    q, r = divmod(y, 4)
    return 4 * q + (0, 0, 2, 4)[r]


def apply(word: Any, x: int) -> int:
    for t in word:
        x = land(x + t)
    return x


def legal(low: int, high: int) -> list:
    return [x for x in range(low, high + 1) if x <= 0 or not x & 1]


def differing_seed(w: Any, v: Any) -> int | None:
    """First seed on which two words differ, or None. The window is the one proved sufficient in Lean."""
    n = max(sum(abs(t) + 1 for t in word) for word in (w, v))
    for x in legal(-n, n + 3):
        if apply(w, x) != apply(v, x):
            return x
    return None


# ---------------------------------------------- freeness by a squared automaton


def up_letter(phase: int, a: int) -> tuple:
    """A letter put in front of a word F with F(2) - F(0) = phase. On the upper grid F(x + 4) = F(x) + 4."""

    def after(x: int) -> int:
        q, r = divmod(land(x), 4)
        return 4 * q + (phase if r else 0)

    return [after(j) - after(j - 1) for j in range(1, a + 1)], after(a + 2) - after(a)


def down_letter(phase: int, b: int) -> tuple:
    """A letter -b after a word that sends seeds 0, 4, 8, ... to phase, phase + 4, ... ."""
    tape = [1 if h >= phase and not (h - phase) & 3 else 0 for h in range(b)]
    first = phase
    while first < b:
        first += 4
    return tape, land(first - b)


def is_free(letters: Any, up: bool) -> bool:
    """Unambiguity test. States are single symbols inside a letter, so no residual strings are kept.

    Two words with one map are two paths with one label. They leave a common phase by different letters and meet
    again at a common phase. For downward letters the seeds are multiples of four, which is enough: a common odd
    first letter extends an equality to all seeds, and two even letters commute on every seed.
    """
    step = up_letter if up else down_letter
    start = 2 if up else 0
    phases = [start]
    exits: dict = {}
    tape: dict = {}
    for p in phases:
        for a in letters:
            tape[p, a], q = step(p, a)
            exits[p, a] = q
            if q not in phases:
                phases.append(q)

    def moves(state: tuple) -> list:
        """(symbol, next state) for every way to read one more symbol. A state (p, 0, 0) sits between letters."""
        p, a, i = state
        options = [(a, i)] if a else [(b, 0) for b in letters]
        return [(tape[p, b][j], (p, b, j + 1) if j + 1 < b else (exits[p, b], 0, 0)) for b, j in options]

    seen = set()
    todo = []

    def visit(left: tuple, right: tuple) -> bool:
        if left == right and not left[1]:
            return True
        key = (left, right) if left <= right else (right, left)
        if key not in seen:
            seen.add(key)
            todo.append(key)
        return False

    for p in phases:
        for (s, left), (t, right) in itertools.combinations(moves((p, 0, 0)), 2):
            if s == t and visit(left, right):
                return False
    for left, right in todo:
        for s, one in moves(left):
            for t, two in moves(right):
                if s == t and visit(one, two):
                    return False
    return True


# ------------------------------------------------ the seventeen patterns as sets

# Each rule reads a tuple of letters of one set, repeats allowed, so distinctness is written out where it matters.
UP_RULES = (
    (2, lambda t: not t[0] & 3 and not t[1] & 3 and t[0] != t[1]),
    (3, lambda t: not t[0] & 3 and t[1] & 3 and t[2] & 3 and t[1] != t[2] and not mod(t[1] - t[2], t[0])),
    (3, lambda t: not t[0] & 3 and t[1] & 1 and t[2] & 3 and (t[1] - t[2]) & 3),
    (3, lambda t: t[0] & 1 and t[0] != t[1] and not (t[0] - t[1]) & 3 and t[2] & 3 and (t[0] - t[2]) & 3),
    (2, lambda t: t[0] & 1 and t[1] == 2 * t[0]),
    (3, lambda t: t[0] & 3 == 1 and t[1] & 3 == 3 and t[2] & 3 == 2
     and not (mod(t[2] - 2 * t[0], t[0] + t[1]) and mod(t[2] - 2 * t[1], t[0] + t[1]))),
    (4, lambda t: t[0] & 3 == 1 and t[1] & 3 == 3 and t[2] & 3 == 2 and t[3] & 3 == 2 and t[2] != t[3]
     and not mod(t[2] - t[3], t[0] + t[1])),
    (2, lambda t: t[0] & 3 == 3 and t[1] in (1, 2)),
    (3, lambda t: t[0] == 1 and t[1] & 3 == 2 and t[2] & 3 == 2 and t[1] != t[2]),
    (3, lambda t: t[0] == 2 and t[1] & 3 == 1 and t[2] & 3 == 2 and t[2] != 2),
)
DOWN_RULES = (
    (2, lambda t: not t[0] & 1 and not t[1] & 1 and t[0] != t[1]),
    (3, lambda t: not t[0] & 1 and t[1] & 1 and t[2] & 1 and t[1] != t[2] and not mod(t[1] - t[2], t[0])),
    (3, lambda t: t[0] == 3 and not t[1] & 3 and t[2] & 3 == 1),
    (2, lambda t: t[0] == 3 and t[1] & 3 == 2),
    (2, lambda t: t[0] == 1 and t[1] == 2),
    (3, lambda t: t[0] == 3 and t[1] & 3 == 1 and t[2] & 3 == 1 and t[1] != t[2]),
    (4, lambda t: t[0] == 3 and t[1] & 3 == 1 and t[2] & 3 == 3 and t[3] & 3 == 3 and t[2] != t[3]
     and not mod(t[2] - t[3], t[1] + 3)),
)


def rule_masks(rule: tuple) -> set:
    """Letter sets on which a rule fires. A mask has bit i for the magnitude i + 1."""
    arity, test = rule
    return {mask_of(t) for t in itertools.product(range(1, TOP + 1), repeat=arity) if test(t)}


def mask_of(letters: Any) -> int:
    out = 0
    for a in letters:
        out |= 1 << a - 1
    return out


def family(masks: Any) -> int:
    """A set of masks as one integer with a bit for each of the 2^TOP masks."""
    out = 0
    for m in masks:
        out |= 1 << m
    return out


def lacking(i: int) -> int:
    """All masks without bit i."""
    width = 1 << i
    out = (1 << width) - 1
    size = 2 * width
    while size < 1 << TOP:
        out |= out << size
        size *= 2
    return out


def list_masks(fam: int) -> list:
    text = bin(fam)[:1:-1]
    out = []
    at = text.find("1")
    while at >= 0:
        out.append(at)
        at = text.find("1", at + 1)
    return out


def magnitudes(mask: int) -> list:
    return [i + 1 for i in range(TOP) if mask >> i & 1]


def sweep(rules: tuple) -> dict:
    """The rule table on every set of magnitudes up to TOP, with minimal bad sets and maximal free sets."""
    absent = [lacking(i) for i in range(TOP)]

    def supersets(fam: int) -> int:
        for i in range(TOP):
            fam |= (fam & absent[i]) << (1 << i)
        return fam

    everything = (1 << (1 << TOP)) - 1
    fired = [rule_masks(rule) for rule in rules]
    closed = [supersets(family(masks)) for masks in fired]
    bad = 0
    for fam in closed:
        bad |= fam
    free = everything ^ bad
    covered = blocked = 0
    layers = [1]
    for i in range(TOP):
        covered |= (bad & absent[i]) << (1 << i)
        blocked |= free >> (1 << i) & absent[i]
        layers = [(layers[k] if k < len(layers) else 0) | (layers[k - 1] << (1 << i) if k else 0)
                  for k in range(len(layers) + 1)]
    minimal = list_masks(bad & ~covered)
    maximal = list_masks(free & ~blocked)
    hits = {m: [i for i, fam in enumerate(closed, 1) if fam >> m & 1] for m in minimal}
    needed = []
    for i in range(1, len(rules) + 1):
        needed.append(magnitudes(min(m for m in minimal if hits[m] == [i])))
    sizes = [(free & layer).bit_count() for layer in layers]
    return {
        "bad": bad,
        "free_with_empty": free.bit_count(),
        "not_free": bad.bit_count(),
        "free_by_size": [n for n in sizes[1:] if n],
        "minimal": sorted(((magnitudes(m), hits[m]) for m in minimal), key=lambda row: (len(row[0]), row[0])),
        "maximal": sorted(magnitudes(m) for m in maximal),
        "needed": needed,
    }


def table_free(refs: dict, letters: Any, up: bool) -> bool:
    return not refs["up" if up else "down"]["bad"] >> mask_of(letters) & 1


COLLISION_SHAPE = {"set": [int], "patterns": [int], "left": [int], "right": [int]}
SIDE_SHAPE = {"sets": int, "free": int, "not_free": int, "direct_searches": int, "free_by_size": [int],
              "minimal_by_size": [int], "needed_rule_examples": [[int]], "minimal_obstructions": [COLLISION_SHAPE],
              "maximal_free": [[int]]}


def validate_collision(row: Any, up: bool) -> dict:
    """Two different words over the set, using every letter, with one map."""
    keys_are(row, "set patterns left right", "COLLISION_KEYS")
    require(shaped(row, COLLISION_SHAPE), "COLLISION_TYPE")
    for w in (row["left"], row["right"]):
        require(all((t if up else -t) in row["set"] for t in w), "COLLISION_LETTER")
    require(row["left"] != row["right"], "COLLISION_SAME_WORD")
    used = {abs(t) for t in row["left"] + row["right"]}
    require(used == set(row["set"]), "COLLISION_UNUSED_LETTER")
    require(sum(row["left"]) == sum(row["right"]), "COLLISION_SUM")
    require(differing_seed(row["left"], row["right"]) is None, "COLLISION_MAPS_DIFFER", str(row["set"]))
    return {"letters": len(used)}


def validate_side(side: Any, ref: dict) -> dict:
    """Every stored count and list against the sweep."""
    keys_are(side, "sets free not_free direct_searches free_by_size minimal_by_size needed_rule_examples "
             "minimal_obstructions maximal_free", "SIDE_KEYS")
    rows = side["minimal_obstructions"]
    require(isinstance(rows, list), "SIDE_TYPE")
    for row in rows:
        keys_are(row, "set patterns left right", "COLLISION_KEYS")
    require(shaped(side, SIDE_SHAPE), "SIDE_TYPE")
    require(same(side["sets"], (1 << TOP) - 1), "SIDE_SETS")
    require(same(side["free"], ref["free_with_empty"] - 1), "SIDE_FREE")
    require(same(side["not_free"], ref["not_free"]), "SIDE_NOT_FREE")
    require(same(side["free_by_size"], ref["free_by_size"]), "SIDE_FREE_BY_SIZE")
    require(same([[r["set"], r["patterns"]] for r in rows], [list(r) for r in ref["minimal"]]), "SIDE_MINIMAL")
    by_size = [sum(1 for r in rows if len(r["set"]) == n) for n in (2, 3, 4)]
    require(same(side["minimal_by_size"], by_size) and sum(by_size) == len(rows), "SIDE_MINIMAL_BY_SIZE")
    require(same(side["direct_searches"], ref["free_with_empty"] - 1 + len(rows)), "SIDE_SEARCHES")
    require(same(side["needed_rule_examples"], ref["needed"]), "SIDE_NEEDED")
    require(same(side["maximal_free"], ref["maximal"]), "SIDE_MAXIMAL")
    return {"free_with_empty_set": side["free"] + 1, "not_free": side["not_free"], "minimal_by_size": by_size,
            "maximal_free": len(ref["maximal"]), "patterns_all_needed": len(ref["needed"])}


def validate_classification(obj: Any, refs: dict) -> dict:
    keys_are(obj, "schema largest_magnitude up down", "CLASSIFICATION_KEYS")
    require(obj["schema"] == "k2.classification.v1", "CLASSIFICATION_SCHEMA")
    require(same(obj["largest_magnitude"], TOP), "CLASSIFICATION_RANGE")
    return {name: validate_side(obj[name], refs[name]) for name in ("up", "down")}


def decide_all(obj: Any, refs: dict) -> dict:
    """The part that proves the table right on the whole range.

    A set is bad when it contains a bad set, and each minimal bad set has two words with one map. A set is free when
    it lies in a free set, and each maximal free set passes the automaton test.
    """
    out: dict = {}
    for name in ("up", "down"):
        up = name == "up"
        for row in obj[name]["minimal_obstructions"]:
            validate_collision(row, up)
        for letters in refs[name]["maximal"]:
            require(is_free(letters, up), "MAXIMAL_NOT_FREE", str(letters))
        quartets = [row[0] for row in refs[name]["minimal"] if len(row[0]) == 4]
        for q in quartets:
            require(not is_free(q, up) and all(is_free(t, up) for t in itertools.combinations(q, 3)), "QUARTET")
        out[name] = {"collisions_checked": len(refs[name]["minimal"]), "free_sets_decided": len(refs[name]["maximal"]),
                     "sharp_quartets": quartets}
    require(out["up"]["sharp_quartets"] == [[5, 6, 7, 18]], "QUARTET_UP")
    require(out["down"]["sharp_quartets"] == [[3, 5, 7, 15], [3, 7, 9, 19]], "QUARTET_DOWN")
    asymmetry = [[s, is_free(s, True), is_free(s, False)] for s in ([1, 3], [3, 5], [5, 7, 9, 13])]
    require(asymmetry == [[[1, 3], False, True], [[3, 5], True, True], [[5, 7, 9, 13], False, True]], "ASYMMETRY")
    out["set_up_free_down_free"] = asymmetry
    return out


# ------------------------------------------------------------ the family {a, 2a}


def choose(n: int, k: int) -> int:
    out = 1
    for i in range(k):
        out = divmod(out * (n - i), i + 1)[0]
    return out


def reduced_words() -> tuple:
    """Coefficients of the two generating functions: reduced words by length and number of free slots."""
    high = FULL + FULL // 2 + 4
    width = high // 3 + 2
    h: dict = {}
    f: dict = {}
    for n in range(high + 1):
        for s in range(width):
            h[n, s] = (1 if s == 0 and n < 2 else 0) + h.get((n - 1, s), 0) + h.get((n - 2, s), 0) \
                - h.get((n - 3, s), 0) + h.get((n - 3, s - 1), 0)
            f[n, s] = (1 if s == n == 0 else 0) + f.get((n - 1, s), 0) + h.get((n - 1, s), 0)
    return f, h, high, width


def class_histogram(coefficient: dict, n: int, width: int) -> dict:
    """Class size to number of classes among the 2^n words of length n."""
    out: dict = {}
    for s in range(width):
        for k in range(s + 1):
            count = coefficient.get((n + k, s), 0)
            if count:
                out[choose(s, k)] = out.get(choose(s, k), 0) + count
    return out


def raw_histogram(letters: tuple, seeds: list, last: tuple, length: int) -> list:
    """For each length, class sizes counted from the raw maps on the given seeds, with fixed last letters."""
    level = [tuple(seeds)]
    out = []
    for _ in range(length + 1):
        tally: dict = {}
        for row in level:
            key = tuple(apply(last, x) for x in row) if last else row
            tally[key] = tally.get(key, 0) + 1
        sizes: dict = {}
        for n in tally.values():
            sizes[n] = sizes.get(n, 0) + 1
        out.append(sizes)
        level = [tuple(land(x + t) for x in row) for row in level for t in letters]
    return out


def double_reference() -> dict:
    """Counts for {a, 2a} from the series, checked against raw maps and against the downward pair {-1, -2}."""
    f, h, high, width = reduced_words()
    require(all(f[n, width - 1] == 0 for n in range(high + 1)), "SERIES_WIDTH")
    for (n, s), count in f.items():
        attained = n >= 1 and 1 + 3 * s <= n or (n, s) == (0, 0)
        require((count > 0) == attained, "SERIES_RANGE")
    full = [class_histogram(f, n, width) for n in range(FULL + 1)]
    after = [class_histogram(h, n, width) for n in range(FULL + 1)]
    for n in range(FULL + 1):
        require(sum(k * v for k, v in full[n].items()) == 1 << n, "SERIES_MASS")
        require(sum(k * v for k, v in after[n].items()) == 1 << n, "SERIES_MASS")
    classes = [sum(row.values()) for row in full]
    for n in range(FULL - 5):
        c = classes[n:n + 7]
        require(c[6] + 6 * c[3] + c[0] == 3 * c[5] + 3 * c[2] + 2 * c[1], "SERIES_RECURRENCE")
    up_seeds = legal(-2 * DUAL, 2)
    raw_full = raw_histogram((1, 2), up_seeds, (), DUAL)
    require(raw_full == full[:DUAL + 1], "RAW_CLASSES")
    require(raw_histogram((1, 2), legal(-2 * DUAL - 1, 2), (1,), DUAL) == after[:DUAL + 1], "RAW_CLASSES")
    for a in (3, 5, 7):
        require(raw_histogram((a, 2 * a), legal(-20 * a, 2), (), 10) == full[:11], "RAW_ODD_FACTOR")
    even = [x for x in range(0, 2 * DUAL + 8, 2)]
    require(raw_histogram((-1, -2), even, (), DUAL) == full[:DUAL + 1], "DUALITY")
    require(raw_histogram((-1, -2), even[::2], (), DUAL) == after[:DUAL + 1], "DUALITY")
    return {"full": full, "after": after, "words_compared": 2 * ((2 << DUAL) - 1)}


def validate_double(obj: Any, ref: dict) -> dict:
    keys_are(obj, "schema last_length classes classes_after_a class_sizes", "DOUBLE_KEYS")
    require(shaped(obj, {"schema": str, "last_length": int, "classes": [str], "classes_after_a": [str],
                         "class_sizes": [[[int]]]}), "DOUBLE_TYPE")
    require(obj["schema"] == "k2.double_family.v1" and same(obj["last_length"], FULL), "DOUBLE_SCHEMA")
    require(same(obj["classes"], [str(sum(r.values())) for r in ref["full"]]), "DOUBLE_CLASSES")
    require(same(obj["classes_after_a"], [str(sum(r.values())) for r in ref["after"]]), "DOUBLE_CLASSES_AFTER_A")
    rows = [[[size, r[size]] for size in sorted(r)] for r in ref["full"][:DUAL + 1]]
    require(same(obj["class_sizes"], rows), "DOUBLE_CLASS_SIZES")
    last = ref["full"][FULL]
    return {"lengths": FULL + 1, "classes_at_10": obj["classes"][10], "classes_at_128": obj["classes"][FULL],
            "bits_at_128": sum(last.values()).bit_length(), "largest_class_at_128": max(last),
            "duality_words_compared": ref["words_compared"]}


# ---------------------------------------------------------------- mixed signs


def block(x: int, t: int, n: int) -> int:
    """Add the letter t to x, n times, in a bounded number of operations."""
    if t > 0 and x <= 0:
        still = divmod(-x, t)[0]
        if still >= n:
            return x + n * t
        x = land(x + (still + 1) * t)
        n -= still + 1
    if not n:
        return x
    if t > 0:
        if not t & 1:
            return x + n * t
        return land(x + t) + (n - 1) * (land((t & 3) + 4) - 4 + t - (t & 3))
    if x <= 0 or x + t <= 0:
        return x + n * t
    x = land(x + t)
    n -= 1
    fall = -t if not t & 1 else -t - 1 if -t & 3 == 1 else -t + 1
    if not fall:
        return x if x > 0 else x + n * t
    # From a multiple of four each step falls by the same amount while the exact sum stays positive.
    jumps = min(n, divmod(x - 1 + fall + t, fall)[0])
    if x + t <= 0:
        jumps = 0
    x -= jumps * fall
    n -= jumps
    while n and x > 0:
        x = land(x + t)
        n -= 1
    return x + n * t


def check_block() -> int:
    """The shortcut above against single steps."""
    done = 0
    for t in list(range(-PAIRS, 0)) + list(range(1, PAIRS + 1)):
        for seed in legal(-3 * abs(t) - 5, 4 * abs(t) + 9):
            x = seed
            for n in range(7):
                require(block(seed, t, n) == x, "BLOCK_SHORTCUT", str((seed, t, n)))
                x = land(x + t)
                done += 1
    return done


def mixed_reference(a: int, b: int) -> list:
    """Proves that the two words built from the letters a and -b have one map. Returns the row of the table.

    P is a repeated r times, Q is -b repeated s times, U = PQ, V = QQPP and W = QPQP.
    """
    g = max(d for d in range(1, min(a, b) + 1) if not mod(a, d) and not mod(b, d))
    r, s = 2 * b // g, 2 * a // g
    length_sum = r * a
    if a == b:
        for x in legal(-4 * a, 8 * a + 16):
            require(apply((-b, -b, a, a), x) == apply((-b, a, -b, a), x), "MIXED_EQUAL_MAGNITUDE")
    big = 4 * (a + b) * (r + s)
    p = block(big, a, r) - big
    q = block(big, -b, s) - big
    drift = p + q
    high = 2 * s * (b + 1) + 4
    count = length_sum + high + 1

    def one(x: int) -> int:
        return block(block(x, a, r), -b, s)

    def left(x: int) -> int:
        return block(block(x, -b, 2 * s), a, 2 * r)

    def right(x: int) -> int:
        for t, n in ((-b, s), (a, r), (-b, s), (a, r)):
            x = block(x, t, n)
        return x

    if a == b:
        return [a, b, drift, high, count, 4]
    require(r * a == s * b, "MIXED_SUM")
    # Seeds at most zero come back exactly. Seeds from high on never reach the boundary, so two phases are enough.
    require(left(0) == right(0) == 0 and high - 2 * s * (b + 1) > 0, "MIXED_LOW")
    require(all(left(x) == right(x) for x in (high, high + 2, high + 4, high + 6)), "MIXED_HIGH")
    if drift == 0:
        require(all(left(x) == right(x) for x in range(0, high, 2)), "MIXED_NO_DRIFT")
        return [a, b, drift, high, count, 2 * (r + s)]
    if drift > 0:
        # Below some seed U does not move up, so repetition stays at most zero. Every seed above it climbs past high.
        stay = max(x for x in range(-length_sum, 1) if one(x) <= x)
        require(all(one(x) > x for x in legal(stay + 1, high + 6)), "MIXED_CLIMB")
        require(high - stay <= count, "MIXED_COUNT")
    else:
        # Both words keep [0, high) inside [0, limit], and repeated U sends that whole interval to one value.
        limit = high + 2 * (r + s)
        require(0 <= left(high - 2) <= limit and 0 <= right(high - 2) <= limit, "MIXED_INTERVAL")
        x, y = 0, limit
        steps = 0
        while x != y or one(x) != x:
            require(steps < count, "MIXED_COUNT")
            x, y = one(x), one(y)
            steps += 1
    return [a, b, drift, high, count, (count + 2) * (r + s)]


def mixed_words(row: list) -> tuple:
    """The two words written out."""
    a, b, drift, _, count, _ = row
    if a == b:
        return (-b, -b, a, a), (-b, a, -b, a)
    g = max(d for d in range(1, min(a, b) + 1) if not mod(a, d) and not mod(b, d))
    p, q = (a,) * (2 * b // g), (-b,) * (2 * a // g)
    v, w = q + q + p + p, q + p + q + p
    if drift > 0:
        return (p + q) * count + v, (p + q) * count + w
    if drift < 0:
        return v + (p + q) * count, w + (p + q) * count
    return v, w


def validate_mixed(obj: Any, ref: list) -> dict:
    keys_are(obj, "schema largest_magnitude columns rows", "MIXED_KEYS")
    require(shaped(obj, {"schema": str, "largest_magnitude": int, "columns": [str], "rows": [[int]]}), "MIXED_TYPE")
    require(obj["schema"] == "k2.mixed_pairs.v1" and same(obj["largest_magnitude"], PAIRS), "MIXED_SCHEMA")
    require(obj["columns"] == ["a", "b", "drift", "high", "repetitions", "length"], "MIXED_COLUMNS")
    require(len(obj["rows"]) == len(ref) == PAIRS * PAIRS, "MIXED_ROW_COUNT")
    for got, want in zip(obj["rows"], ref):
        require(same(got, want), "MIXED_ROW", str(want[:2]))
    spelled = 0
    for row in ref:
        if row[5] * (max(row[:2]) + 1) <= 500:
            w, v = mixed_words(row)
            require(len(w) == len(v) == row[5] and sorted(w) == sorted(v) and sum(w) == 0 and w != v, "MIXED_WORDS")
            require(differing_seed(w, v) is None, "MIXED_WORDS")
            spelled += 1
    signs = [sum(1 for r in ref if r[2] < 0), sum(1 for r in ref if r[2] == 0), sum(1 for r in ref if r[2] > 0)]
    return {"pairs": len(ref), "drift_negative_zero_positive": signs, "pairs_also_spelled_out": spelled}


# ----------------------------------------------------------------- binary32


def encode(n: int) -> int:
    """Bits of the binary32 value nearest to an integer, ties to even, from integers alone."""
    if n == 0:
        return 0
    size = abs(n)
    exponent = size.bit_length() - 1
    if exponent > 23:
        unit = 1 << exponent - 23
        q, r = divmod(2 * size + unit, 2 * unit)
        if r == 0 and q & 1:
            q -= 1
    else:
        q = size << 23 - exponent
    if q >> 24:
        q >>= 1
        exponent += 1
    return (n < 0) << 31 | exponent + 127 << 23 | q & (1 << 23) - 1


def decode(u: int) -> int:
    """Integer value of a bit pattern. Every value in this study is an integer."""
    if not u & (1 << 31) - 1:
        return 0
    exponent = (u >> 23 & 255) - 150
    q = 1 << 23 | u & (1 << 23) - 1
    if exponent >= 0:
        value = q << exponent
    else:
        require(not q & (1 << -exponent) - 1, "ORACLE_NOT_INTEGER")
        value = q >> -exponent
    return -value if u >> 31 else value


def accumulate(word: Any, u: int) -> int:
    for t in word:
        u = encode(decode(u) + t)
    return u


def hex_row(values: Any) -> str:
    return "".join(u.to_bytes(4, "big").hex() for u in values)


B = 1 << 24
CONTROLS = (
    ("up_3_5_order", (3, 5) * 16, (5, 3) * 16, [B - 122]),
    ("down_5_7_order", (-5, -7) * 16, (-7, -5) * 16, [B + 8]),
    ("down_3_5_order", (-3, -5) * 16, (-5, -3) * 16, [B + 4]),
    ("down_1_5_order", (-1, -5), (-5, -1), [B + 4]),
    ("phase_trap", (-2, -2, -1, -2, -1), (-1, -2, -1, -2, -2), [B + 2]),
    ("phase_trap_multiples_of_4", (-2, -2, -1, -2, -1), (-1, -2, -1, -2, -2), list(range(B, B + 41, 4))),
    ("second_boundary_6_1_1_10_1", (6, 1, 1, 10, 1), (10, 1, 1, 6, 1), [2 * B - 4]),
    ("second_boundary_6_5_7_5", (6, 5, 7, 5), (18, 5), [2 * B - 16]),
    ("equal_up_f9", (6, 1, 1, 10, 1), (10, 1, 1, 6, 1), [B + x for x in legal(-19, 2)]),
    ("equal_up_quartet", (6, 5, 7, 5), (18, 5), [B + x for x in legal(-23, 2)]),
    ("equal_up_1_2", (1, 1, 2, 2, 2, 1), (2, 2, 1, 1, 2, 1), [B + x for x in legal(-9, 2)]),
    ("equal_down_quartet_5", (-3, -5, -3, -7, -15), (-3, -15, -5, -3, -7), [B + x for x in legal(-40, 80)]),
    ("equal_down_quartet", (-3, -5, -3, -7), (-3, -15), [B + x for x in legal(-40, 80)]),
    ("equal_down_1_2", (-1, -1, -2, -1, -2, -2), (-1, -2, -2, -1, -2, -1), [B + x for x in legal(-20, 40)]),
    ("equal_mixed_5_3", (5, -3, -3, 5, 5), (-3, 5, -3, 5, 5), [B + x for x in legal(-60, 60)]),
    ("equal_mixed_1_1", (1, 1, -1, 1), (1, -1, 1, 1), [B + x for x in legal(-20, 20)]),
)
EXPECTED_BITS = {
    "up_3_5_order": "4b800002 4b800004", "down_5_7_order": "4b7fff49 4b7fff47",
    "down_3_5_order": "4b7fff83 4b7fff84", "down_1_5_order": "4b7fffff 4b7ffffe", "phase_trap": "4b7ffffa 4b7ffff9",
    "second_boundary_6_1_1_10_1": "4c000002 4c000004", "second_boundary_6_5_7_5": "4c000002 4c000001",
}
PANELS = ((-5, -7), (-3, -5), (-3, -7), (-1, -2), (-2, -4), (1, 2), (3, 5))
ARMS = ("arm64_scalar_fadd", "apple7_metal_add", "apple7_metal_fma", "apple7_metal_simdgroup_matrix")


def oracle_reference() -> dict:
    """Every expected word of the hardware record, from integer rounding."""
    pairs = []
    for name, w, v, seeds in CONTROLS:
        start = [encode(x) for x in seeds]
        require([decode(u) for u in start] == seeds, "ORACLE_SEED", name)
        rows = [[accumulate(word, u) for u in start] for word in (w, v, (sum(w),))]
        require(sum(w) == sum(v), "ORACLE_SUM", name)
        require((rows[0] == rows[1]) == (name not in EXPECTED_BITS), "ORACLE_EQUALITY", name)
        if name in EXPECTED_BITS:
            require(hex_row(rows[0]) + " " + hex_row(rows[1]) == EXPECTED_BITS[name], "ORACLE_BITS", name)
        pairs.append({"name": name, "left": list(w), "right": list(v), "seeds": seeds, "seed_bits": hex_row(start),
                      "words": {"left": hex_row(rows[0]), "right": hex_row(rows[1]), "sum_first": hex_row(rows[2])}})
    panels = []
    for letters in PANELS:
        m = max(abs(t) for t in letters)
        offsets = list(range(0, 10 * m + 15, 2)) if letters[0] < 0 else legal(-10 * m, 2)
        memo: dict = {}
        level = [tuple(encode(B + x) for x in offsets)]
        for _ in range(10):
            fresh = []
            for row in level:
                for t in letters:
                    out = []
                    for u in row:
                        if (u, t) not in memo:
                            memo[u, t] = encode(decode(u) + t)
                        out.append(memo[u, t])
                    fresh.append(tuple(out))
            level = fresh
        keep = [i for i, x in enumerate(offsets) if not x & 3]
        rows = [hex_row(row) for row in level]
        panels.append({"letters": list(letters), "seeds": [B + x for x in offsets], "rows": rows,
                       "distinct": len(set(level)), "sha256": sha("".join(rows).encode("ascii")),
                       "distinct_step_4": len({tuple(row[i] for i in keep) for row in level})})
    require([p["distinct"] for p in panels] == [1024, 1024, 1024, 858, 11, 858, 1024], "ORACLE_COUNTS")
    require([p["distinct_step_4"] for p in panels[:5]] == [1024, 1024, 1024, 757, 11], "ORACLE_COUNTS")
    return {"pairs": pairs, "panels": panels}


def validate_controls(obj: Any, ref: dict) -> dict:
    """The generator's own predictions."""
    keys_are(obj, "schema controls length_ten_rows", "CONTROLS_KEYS")
    require(shaped(obj, {"schema": str, "controls": [dict], "length_ten_rows": [dict]}), "CONTROLS_TYPE")
    require(obj["schema"] == "k2.fp32_controls.v1", "CONTROLS_SCHEMA")
    want = []
    for p in ref["pairs"]:
        if p["name"] in EXPECTED_BITS:
            want.append({"name": p["name"], "left": p["left"], "right": p["right"], "seed": p["seeds"][0],
                         "left_bits": p["words"]["left"], "right_bits": p["words"]["right"],
                         "sum_first_bits": p["words"]["sum_first"]})
    require(same(obj["controls"], want), "CONTROLS_BITS")
    rows = []
    for p in ref["panels"]:
        entry: dict = {"letters": p["letters"]}
        if p["letters"][0] < 0:
            entry["step_2"] = p["distinct"]
            entry["step_4"] = p["distinct_step_4"]
        else:
            entry["step_1"] = p["distinct"]
        rows.append(entry)
    require(same(obj["length_ten_rows"], rows), "CONTROLS_COUNTS")
    return {"controls": len(want), "panels": len(rows)}


HARDWARE = {"chip": "Apple M1 Max", "gpu": "Apple M1 Max", "gpu_cores": 32, "apple7_family": True,
            "apple8_family": False, "simd_width": 32, "macos": "27.2", "fpcr": 0}
BUILD = {"compiler": "Apple LLVM 21.0.0 (clang-2100.3.34.2)", "metal_language": "3.2", "metal_math_mode": "safe",
         "metal_functions": "precise", "metal_contract": "off",
         "flags": ["-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fobjc-arc"]}


def validate_hardware(obj: Any, ref: dict) -> dict:
    """Every recorded word of every arm against the integer oracle."""
    keys_are(obj, "schema hardware build arms pairs word_panels", "HARDWARE_KEYS")
    require(shaped(obj, {"schema": str, "hardware": dict, "build": dict, "arms": dict, "pairs": [dict],
                         "word_panels": [dict]}), "HARDWARE_TYPE")
    require(obj["schema"] == "k2.m1max_fp32_witness.v1", "HARDWARE_SCHEMA")
    require(same(obj["hardware"], HARDWARE), "HARDWARE_IDENTITY")
    require(same(obj["build"], BUILD), "HARDWARE_BUILD")
    status = {name: "executed" for name in ARMS}
    status.update({"amx": "untested", "neon_vector": "untested", "cuda": "untested"})
    require(same(obj["arms"], status), "HARDWARE_ARMS")
    require(len(obj["pairs"]) == len(ref["pairs"]), "HARDWARE_PAIR_COUNT")
    counts = {name: 0 for name in ARMS}
    for got, want in zip(obj["pairs"], ref["pairs"]):
        keys_are(got, "name left right seeds seed_bits " + " ".join(ARMS), "HARDWARE_PAIR_KEYS")
        for field in ("name", "left", "right", "seeds", "seed_bits"):
            require(same(got[field], want[field]), "HARDWARE_PAIR_INPUT", want["name"] + " " + field)
        for arm in ARMS:
            require(same(got[arm], want["words"]), "HARDWARE_PAIR_BITS", want["name"] + " " + arm)
            counts[arm] += 3 * len(want["seeds"])
    digested = 0
    require(len(obj["word_panels"]) == len(ref["panels"]), "HARDWARE_PANEL_COUNT")
    for got, want in zip(obj["word_panels"], ref["panels"]):
        keys_are(got, "letters length seeds distinct_rows sha256 " + " ".join(ARMS[:2]), "HARDWARE_PANEL_KEYS")
        require(same(got["letters"], want["letters"]) and same(got["seeds"], want["seeds"])
                and same(got["length"], 10), "HARDWARE_PANEL_INPUT")
        for arm in ARMS[:2]:
            require(same(got[arm], want["rows"]), "HARDWARE_PANEL_BITS", arm)
            counts[arm] += 1024 * len(want["seeds"])
        require(same(got["distinct_rows"], {arm: want["distinct"] for arm in ARMS}), "HARDWARE_PANEL_DISTINCT")
        require(same(got["sha256"], {arm: want["sha256"] for arm in ARMS}), "HARDWARE_PANEL_DIGEST")
        digested += 1024 * len(want["seeds"])
    return {"recorded_words_matched": counts, "bit_mismatches": 0, "words_matched_by_digest_per_other_arm": digested,
            "distinct_rows_all_seeds": [p["distinct"] for p in ref["panels"]],
            "distinct_rows_seeds_divisible_by_4": [p["distinct_step_4"] for p in ref["panels"][:5]]}


# ------------------------------------------------- decoys, symmetries, verdict

SLICES = ("order_traps", "direction_traps", "triple_traps", "quartet_traps")


def decoy_sum_only(w: Any, v: Any) -> bool:
    """Real addition commutes, so equal sums are taken to give equal results."""
    return sum(w) == sum(v)


def decoy_ignore_sign(letters: Any, up: bool) -> bool:
    """Uses the magnitudes and forgets the sign, so a downward set gets the upward answer."""
    return is_free(letters, True)


def decoy_pairs_only(letters: Any, up: bool) -> bool:
    """A set is taken to be free when all its pairs are free."""
    return all(is_free(t, up) for t in itertools.combinations(letters, 2))


def decoy_triples_only(letters: Any, up: bool) -> bool:
    """A set is taken to be free when all its triples are free."""
    return all(is_free(t, up) for t in itertools.combinations(letters, 3))


def decoy_table() -> dict:
    return {"order_traps": decoy_sum_only, "direction_traps": decoy_ignore_sign, "triple_traps": decoy_pairs_only,
            "quartet_traps": decoy_triples_only}


def build_frames(refs: dict) -> dict:
    """Trap cases for each slice with the true answer, and calibration cases on which the decoy should be right."""
    out: dict = {name: {"traps": [], "calibration": []} for name in SLICES}
    for a, b in itertools.combinations(range(1, TOP + 1), 2):
        for sign in (1, -1):
            w, v = (sign * a, sign * b), (sign * b, sign * a)
            equal = differing_seed(w, v) is None
            out["order_traps"]["calibration" if equal else "traps"].append((w, v, equal))
            out["order_traps"]["calibration"].append((w, (sign * a, sign * a), False))
    for size in (2, 3):
        for s in itertools.combinations(range(1, TOP + 1), size):
            up, down = table_free(refs, s, True), table_free(refs, s, False)
            if up != down:
                out["direction_traps"]["traps"].append((s, False, down))
            elif s[0] < 6 and s[-1] < 12:
                out["direction_traps"]["calibration"].append((s, False, down))
    for name, size in (("triple_traps", 3), ("quartet_traps", 4)):
        for up in (True, False):
            rows = refs["up" if up else "down"]["minimal"]
            out[name]["traps"] += [(tuple(row[0]), up, False) for row in rows if len(row[0]) == size]
            whole = [s for s in itertools.combinations(range(1, 12), size)]
            free = [s for s in whole if table_free(refs, s, up)]
            nested = [s for s in whole if not all(table_free(refs, t, up) for t in itertools.combinations(s, size - 1))]
            out[name]["calibration"] += [(s, up, True) for s in free] + [(s, up, False) for s in nested[:60]]
    return out


def run_decoy(name: str, decoy: Any, frames: dict) -> dict:
    """Runs one heuristic on its traps and on the calibration cases, counting every call."""
    calls = trap_hits = yes_hits = no_hits = 0
    for x, y, truth in frames["traps"]:
        calls += 1
        trap_hits += 1 if decoy(x, y) is truth else 0
    for x, y, truth in frames["calibration"]:
        calls += 1
        hit = decoy(x, y) is truth
        yes_hits += 1 if hit and truth else 0
        no_hits += 1 if hit and not truth else 0
    yes = sum(1 for row in frames["calibration"] if row[2])
    return {"calls": calls, "traps": len(frames["traps"]), "trap_hits": trap_hits, "yes_cases": yes,
            "yes_hits": yes_hits, "no_cases": len(frames["calibration"]) - yes, "no_hits": no_hits}


def validate_decoy(row: dict) -> dict:
    """A heuristic counts only if it ran, gives both answers correctly elsewhere, and fails on the traps."""
    require(row["calls"] == row["traps"] + row["yes_cases"] + row["no_cases"] and row["traps"] > 0, "DECOY_NOT_RUN")
    require(row["yes_cases"] > 0 and row["yes_hits"] == row["yes_cases"], "DECOY_NEVER_SAYS_YES")
    require(row["no_cases"] > 0 and row["no_hits"] == row["no_cases"], "DECOY_NEVER_SAYS_NO")
    require(row["trap_hits"] == 0, "DECOY_SURVIVES")
    return row


def exact_answers(frames: dict, refs: dict) -> dict:
    """Trap cases on which a second exact method agrees with the first."""
    out = {name: 0 for name in SLICES}
    for w, v, _ in frames["order_traps"]["traps"]:
        x = differing_seed(w, v)
        # The same seed on real binary32 bits just below 2^24.
        if x is not None and accumulate(w, encode(B + x)) != accumulate(v, encode(B + x)):
            out["order_traps"] += 1
    for name in SLICES[1:]:
        for s, up, truth in frames[name]["traps"]:
            out[name] += 1 if is_free(s, up) is truth and table_free(refs, s, up) is truth else 0
    return out


def partition(words: list, seeds: list) -> list:
    """For each word, the index of the first word with the same map."""
    first: dict = {}
    return [first.setdefault(tuple(apply(w, x) for x in seeds), i) for i, w in enumerate(words)]


def arm_odd_factor(move: Any) -> tuple:
    """Multiplying {1, 2} by an odd factor keeps which words agree and multiplies every exact sum by that factor."""
    good = total = 0
    for factor in (3, 5, 7):
        for n in range(1, 8):
            words = [w for w in itertools.product((1, 2), repeat=n)]
            moved = [tuple(move(t, factor) for t in w) for w in words]
            far = -20 * factor * n
            fits = partition(words, legal(-2 * n, 2)) == partition(moved, legal(-2 * factor * n, 2))
            scaled = all(apply(m, far) - far == factor * (apply(w, far) - far) for w, m in zip(words, moved))
            good += 1 if fits and scaled else 0
            total += 1
    return good, total


def arm_binade(move: Any) -> tuple:
    """Doubling seed and letters raises the exponent field by one and leaves the fraction bits alone."""
    good = total = 0
    for _, w, v, seeds in CONTROLS:
        for word in (w, v):
            one = [accumulate(word, encode(x)) for x in seeds]
            two = [accumulate([move(t, 2) for t in word], encode(move(x, 2))) for x in seeds]
            good += 1 if two == [u + (1 << 23) for u in one] else 0
            total += 1
    return good, total


def arm_sign(move: Any) -> tuple:
    """Negating seed and letters flips the sign bit and nothing else."""
    good = total = 0
    for _, w, v, seeds in CONTROLS:
        for word in (w, v):
            one = [accumulate(word, encode(x)) for x in seeds]
            two = [accumulate([move(t, -1) for t in word], encode(move(x, -1))) for x in seeds]
            good += 1 if two == [u ^ 1 << 31 for u in one] else 0
            total += 1
    return good, total


def arm_reversal(move: Any) -> tuple:
    """Far above the boundary, take a word whose letters are even or 1 mod 4. The largest start with result at most y
    is what the reversed and negated word makes of y. The start is unique, so the word in its old order gives a
    different one unless both orders have one map. Those words are left out, and every case depends on the order.
    """
    good = total = 0
    far = range(200, 208, 2)
    for word in itertools.product((1, 2, 5, 6), repeat=4):
        if all(apply(word, x) == apply(word[::-1], x) for x in far):
            continue
        back = move(word, -1)
        starts = [(apply(back, y), y) for y in far]
        good += 1 if all(apply(word, x) <= y < apply(word, x + 2) for x, y in starts) else 0
        total += 1
    return good, total


def arm_grid(move: Any) -> tuple:
    """Far above the boundary, moving the seed by four moves the result by four."""
    good = total = 0
    for word in itertools.product((-1, -2, -3, -5), repeat=4):
        fits = all(apply(word, move(x, 4)) == apply(word, x) + 4 for x in range(40, 60, 2))
        good += 1 if fits else 0
        total += 1
    return good, total


def scale(x: int, factor: int) -> int:
    return x * factor


def reverse_negate(w: tuple, sign: int) -> tuple:
    return tuple(sign * t for t in reversed(w))


def negate_only(w: tuple, sign: int) -> tuple:
    """The word reversal with the reversal left out. Used by a planted fault."""
    return tuple(sign * t for t in w)


def shift(x: int, by: int) -> int:
    return x + by


def keep(x: Any, _: int) -> Any:
    """The identity. Planted faults put it in place of a real symmetry."""
    return x


def arm_table() -> dict:
    return {"odd_factor": (arm_odd_factor, scale), "binade_shift": (arm_binade, scale), "sign_flip": (arm_sign, scale),
            "word_reversal": (arm_reversal, reverse_negate), "grid_shift": (arm_grid, shift)}


def ratio(n: int, d: int) -> str:
    return str(Fraction(n, d))


def build_verdict(facts: dict) -> dict:
    """Every score is a ratio of counts from checks that just ran."""
    traps = {name: facts["decoys"][name]["traps"] for name in SLICES}
    total = sum(traps.values())
    hits = sum(facts["exact"].values())
    fooled = sum(row["trap_hits"] for row in facts["decoys"].values())
    controls = facts["controls"]
    return {
        "schema": "counterfactual_harness.verdict.v1",
        "slices": [{"id": n, "raw": ratio(facts["exact"][n], traps[n]), "nop_floor": "0", "physical_ceiling": "1"}
                   for n in SLICES],
        "gates": {
            "decoy_collapse": {"real_score": ratio(hits, total), "decoy_score": ratio(fooled, total),
                               "max_decoy_ratio": "1/10", "chance": "0"},
            "equivariance": {"base_score": ratio(hits, total),
                             "perturbed_scores": {n: ratio(good, count) for n, (good, count) in facts["arms"].items()},
                             "max_drop": "0", "required": sorted(facts["arms"])},
            "positive_control": {"control_score": ratio(controls[0], controls[1]), "min_control": "1"},
            "frame_parity": {"expected_count": facts["expected_frames"], "actual_count": facts["evaluated_frames"]},
        },
    }


EXPECTED_FRAMES = 1379


def collect_facts(refs: dict) -> dict:
    frames = build_frames(refs)
    keys = {(name, str(row[:2])) for name in SLICES for row in frames[name]["traps"]}
    evaluated = sum(len(frames[name]["traps"]) for name in SLICES)
    require(len(keys) == evaluated, "FRAME_DUPLICATE")
    known = [differing_seed(w, v) is None for name, w, v, _ in CONTROLS if name[:5] == "equal"]
    decoys = decoy_table()
    return {
        "frames": frames,
        "decoys": {name: validate_decoy(run_decoy(name, decoys[name], frames[name])) for name in SLICES},
        "exact": exact_answers(frames, refs),
        "arms": {name: test(move) for name, (test, move) in arm_table().items()},
        "controls": (sum(1 for ok in known if ok), len(known)),
        "expected_frames": EXPECTED_FRAMES,
        "evaluated_frames": evaluated,
    }


def load_harness(root: Path) -> tuple:
    """The vendored grading function and its strict JSON reader."""
    folder = str(root.joinpath("vendor"))
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from counterfactual_harness import grade_verdict, parse_strict_json

    return grade_verdict, parse_strict_json


GATES = {"decoy_collapse": "GATE_DECOY", "equivariance": "GATE_EQUIVARIANCE",
         "positive_control": "GATE_POSITIVE_CONTROL", "frame_parity": "GATE_FRAME_PARITY"}


def grade(verdict: dict, harness: tuple) -> dict:
    """Runs the vendored grader in memory. A failed gate must bring the score to exactly zero."""
    grade_verdict, parse_strict_json = harness
    report = grade_verdict(parse_strict_json(compact(verdict), exact=True))
    require(set(report["gates"]) == set(GATES), "GATE_SET")
    failed = [name for name in sorted(GATES) if report["gates"][name]["passed"] is not True]
    if failed:
        require(report["final_score"] == "0.000000000000" and report["all_gates_passed"] is False, "GATE_NOT_ZEROED")
        raise VerifyError(GATES[failed[0]], "score " + report["final_score"])
    require(report["all_gates_passed"] is True and report["final_score"] == "1.000000000000"
            and report["score_is_exact"] is True, "GATE_SCORE", report["final_score"])
    return {"final_score": report["final_score"], "gates_passed": len(GATES), "score_is_exact": True}


def validate_shipped_verdict(raw: Any, verdict: dict) -> dict:
    require(same(parse_json(raw), verdict), "VERDICT_CONTENT")
    require(raw == compact(verdict), "VERDICT_BYTES")
    return {"sha256": sha(raw)}


def validate_prior_verdict(raw: Any, verdict: dict) -> dict:
    """A verdict file about to be replaced may hold old values, but it must be a verdict of this study."""

    def alike(a: Any, b: Any) -> bool:
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(alike(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(alike(x, y) for x, y in zip(a, b))
        return True

    old = parse_json(raw)
    require(alike(old, verdict) and old["schema"] == verdict["schema"], "VERDICT_SHAPE", "delete the old file first")
    return {"sha256": sha(raw)}


def validate_provenance(raw: Any) -> dict:
    """Scope and schema only."""
    obj = parse_json(raw)
    keys_are(obj, "schema scope study", "PROVENANCE_KEYS")
    require(shaped(obj, {"schema": str, "scope": str, "study": str}), "PROVENANCE_TYPE")
    require(obj["schema"] == "k2.provenance.v1", "PROVENANCE_SCHEMA")
    require(obj["study"] == "rne-free-alphabet-classification", "PROVENANCE_STUDY")
    require(sha(raw) == PROVENANCE_SHA256, "PROVENANCE_PIN")
    return {"sha256": PROVENANCE_SHA256}


# ------------------------------------------------------------- the one output


def output_state(root: Path, name: str) -> tuple | None:
    """Mode, number of names and other bundle paths with the same inode, from lstat alone. None for a free name."""
    try:
        info = os.lstat(root.joinpath(name))
    except FileNotFoundError:
        return None
    twins = []
    for path, _ in scan_tree(root):
        other = os.lstat(root.joinpath(path))
        if path != name and (other.st_dev, other.st_ino) == (info.st_dev, info.st_ino):
            twins.append(path)
    return info.st_mode, info.st_nlink, twins


def validate_output(state: Any) -> dict:
    """The output is a free name, or a plain file that no other name shares."""
    if state is None:
        return {"new": True}
    mode, links, twins = state
    require(not stat.S_ISLNK(mode), "OUTPUT_SYMLINK")
    require(stat.S_ISREG(mode), "OUTPUT_NOT_REGULAR")
    require(links == 1 and not twins, "OUTPUT_HARDLINK", " ".join(twins))
    return {"new": False}


def write_verdict(root: Path, payload: Any) -> None:
    """Creates a new file and renames it over the target. No existing file is opened for writing."""
    target = root.joinpath(VERDICT_NAME)
    fresh = target.parent.joinpath(".k2_verdict." + str(os.getpid()) + ".tmp")
    try:
        handle = fresh.open("xb")
    except OSError:
        raise VerifyError("OUTPUT_WRITE", "no new file can be created") from None
    try:
        with handle:
            handle.write(payload)
        validate_output(output_state(root, VERDICT_NAME))
        os.replace(fresh, target)
    except (OSError, VerifyError) as exc:
        os.unlink(fresh)
        raise VerifyError(exc.kind if isinstance(exc, VerifyError) else "OUTPUT_WRITE", "nothing was written") from None


# --------------------------------------------------------------------- the runs


def load_bundle(root: Path, optional: tuple) -> dict:
    """Checks the type of every entry with lstat first, and only then opens files."""
    entries = scan_tree(root)
    tree = validate_tree(entries, optional)
    present = {path for path, _ in entries}
    blobs = {name: root.joinpath(name).read_bytes() for name in FILES if name in present and name not in optional}
    return {"entries": entries, "tree": tree, "blobs": blobs, "digests": {n: sha(b) for n, b in blobs.items()}}


def check_text(bundle: dict) -> dict:
    blobs = bundle["blobs"]
    for name in sorted(blobs):
        if not name.startswith("vendor/"):
            validate_text(name, blobs[name])
    out = {}
    for name in GUARD:
        out[name] = guard_source(name, blobs["src/" + name].decode("utf-8"))
    out["generator_scope"] = check_generator_scope(blobs["src/generate_k2_witnesses.py"].decode("utf-8"))
    return out


def references() -> dict:
    return {
        "sides": {"up": sweep(UP_RULES), "down": sweep(DOWN_RULES)},
        "double": double_reference(),
        "block_steps": check_block(),
        "mixed": [mixed_reference(a, b) for a in range(1, PAIRS + 1) for b in range(1, PAIRS + 1)],
        "oracle": oracle_reference(),
    }


def check_witnesses(blobs: dict, ref: dict) -> dict:
    doc = {n: parse_json(blobs["data/" + n]) for n in DATA_FILES if n.endswith(".json") and "data/" + n in blobs}
    ref["doc"] = doc
    table = doc["k2_classification.json"]
    out = {
        "classification": validate_classification(table, ref["sides"]),
        "decisions": decide_all(table, ref["sides"]),
        "double_family": validate_double(doc["k2_double_family.json"], ref["double"]),
        "mixed_pairs": validate_mixed(doc["k2_mixed_pairs.json"], ref["mixed"]),
        "fp32_controls": validate_controls(doc["k2_fp32_controls.json"], ref["oracle"]),
        "hardware": validate_hardware(doc["k2_m1max_fp32_witness.json"], ref["oracle"]),
    }
    out["mixed_pairs"]["single_steps_compared"] = ref["block_steps"]
    return out


def verify(root: Path) -> tuple:
    """The whole bundle. Returns the report and what the fault suite needs."""
    bundle = load_bundle(root, ())
    blobs = bundle["blobs"]
    sources = check_text(bundle)
    manifest = root.joinpath("SHA256SUMS").read_bytes()
    report: dict = {
        "schema": "k2.verifier_report.v1", "status": "PASS", "tree": bundle["tree"],
        "manifest": validate_manifest(manifest, bundle["digests"]), "vendor": validate_vendor(bundle["digests"]),
        "sources": sources, "lean": validate_lean(blobs),
        "provenance": validate_provenance(blobs["data/k2_provenance.json"]),
        "prose": {n: validate_prose(blobs[n].decode("utf-8")) for n in ("README.md", "THEOREM_AND_PROOFS.md")},
    }
    ref = references()
    report.update(check_witnesses(blobs, ref))
    facts = collect_facts(ref["sides"])
    verdict = build_verdict(facts)
    harness = load_harness(root)
    # Graded before the stored file is compared, so a broken symmetry is reported as the gate it fails.
    score = grade(verdict, harness)
    score.update(validate_shipped_verdict(blobs[VERDICT_NAME], verdict))
    report["verdict"] = score
    report["decoys"] = facts["decoys"]
    report["symmetries"] = {n: {"held": good, "cases": count} for n, (good, count) in facts["arms"].items()}
    report["frames"] = facts["evaluated_frames"]
    return report, {"bundle": bundle, "manifest": manifest, "ref": ref, "facts": facts, "verdict": verdict,
                    "harness": harness}


def emit_verdict(root: Path) -> dict:
    """Recomputes the verdict from the witnesses and replaces the file. Only files that change with the verdict or
    after it may be missing or out of date: the old verdict, the two texts, r4.sh and SHA256SUMS."""
    validate_output(output_state(root, VERDICT_NAME))
    bundle = load_bundle(root, ("SHA256SUMS", VERDICT_NAME, "README.md", "THEOREM_AND_PROOFS.md", "r4.sh"))
    blobs = bundle["blobs"]
    check_text(bundle)
    validate_vendor(bundle["digests"])
    validate_lean(blobs)
    validate_provenance(blobs["data/k2_provenance.json"])
    ref = references()
    check_witnesses(blobs, ref)
    verdict = build_verdict(collect_facts(ref["sides"]))
    score = grade(verdict, load_harness(root))
    if VERDICT_NAME in {path for path, _ in bundle["entries"]}:
        validate_prior_verdict(root.joinpath(VERDICT_NAME).read_bytes(), verdict)
    write_verdict(root, compact(verdict))
    return score


# ----------------------------------------------------------------- planted faults


def put(path: tuple, value: Any) -> Any:
    """An edit that sets one place of a nested object. A function as value maps the old content."""

    def edit(obj: Any) -> Any:
        node = obj
        for step in path[:-1]:
            node = node[step]
        node[path[-1]] = value(node[path[-1]]) if callable(value) else value
        return obj

    return edit


def drop(path: tuple, key: str) -> Any:
    """An edit that removes one key of a nested object."""

    def edit(obj: Any) -> Any:
        node = obj
        for step in path:
            node = node[step]
        node.pop(key)
        return obj

    return edit


def nothing(_: Any) -> None:
    """Null in place of a whole object."""
    return None


def flip_hex(text: str) -> str:
    """Change the lowest bit of the first recorded word."""
    return text[:7] + "0123456789abcdef"[int(text[7], 16) ^ 1] + text[8:]


def bump(value: int) -> int:
    return value + 1


def fault_rows(ctx: dict) -> list:
    """Rows of (name, expected kind, clean object, check, edit)."""
    blobs = ctx["bundle"]["blobs"]
    ref = ctx["ref"]
    doc = ref["doc"]
    rows: list = []

    def add(name: str, kind: str, clean: Any, check: Any, edit: Any) -> None:
        rows.append((name, kind, clean, check, edit))

    # Files on disk. The mode list comes from lstat, so a planted entry is a planted mode.
    entries = ctx["bundle"]["entries"]
    regular = stat.S_IFREG | 0o644

    def tree(name: str, kind: str, edit: Any) -> None:
        add(name, kind, entries, validate_tree, edit)

    def with_mode(path: str, mode: int) -> Any:
        return lambda e: [(p, mode if p == path else m) for p, m in e]

    def without(path: str) -> Any:
        return lambda e: [(p, m) for p, m in e if p != path]

    tree("fifo_readme", "TREE_NOT_REGULAR", with_mode("README.md", stat.S_IFIFO | 0o644))
    tree("fifo_manifest", "TREE_NOT_REGULAR", with_mode("SHA256SUMS", stat.S_IFIFO | 0o644))
    tree("socket_data", "TREE_NOT_REGULAR", with_mode("data/k2_verdict.json", stat.S_IFSOCK | 0o644))
    tree("device_script", "TREE_NOT_REGULAR", with_mode("r4.sh", stat.S_IFCHR | 0o644))
    tree("symlink_theorems", "TREE_NOT_REGULAR", with_mode("THEOREM_AND_PROOFS.md", stat.S_IFLNK | 0o755))
    tree("symlink_folder", "TREE_NOT_REGULAR", with_mode("vendor", stat.S_IFLNK | 0o755))
    tree("extra_file", "TREE_EXTRA_FILE", lambda e: e + [("data/notes.txt", regular)])
    tree("extra_binary", "TREE_EXTRA_FILE", lambda e: e + [("hardware/runner", stat.S_IFREG | 0o755)])
    tree("extra_folder", "TREE_FOLDERS", lambda e: e + [("lean/.lake", stat.S_IFDIR | 0o755)])
    tree("missing_manifest", "TREE_NO_MANIFEST", without("SHA256SUMS"))
    tree("missing_script", "TREE_MISSING_FILE", without("r4.sh"))
    tree("missing_witness", "TREE_MISSING_FILE", without("data/k2_m1max_fp32_witness.json"))
    tree("script_not_executable", "TREE_SCRIPT_MODE", with_mode("r4.sh", regular))

    # The place where --emit-verdict writes.
    def output(name: str, kind: str, state: Any) -> None:
        add("output_" + name, kind, (regular, 1, []), validate_output, lambda _: state)

    output("symlink", "OUTPUT_SYMLINK", (stat.S_IFLNK | 0o755, 1, []))
    output("fifo", "OUTPUT_NOT_REGULAR", (stat.S_IFIFO | 0o644, 1, []))
    output("socket", "OUTPUT_NOT_REGULAR", (stat.S_IFSOCK | 0o644, 1, []))
    output("folder", "OUTPUT_NOT_REGULAR", (stat.S_IFDIR | 0o755, 2, []))
    output("null_device", "OUTPUT_NOT_REGULAR", (stat.S_IFCHR | 0o666, 1, []))
    output("second_name_outside", "OUTPUT_HARDLINK", (regular, 2, []))
    output("second_name_in_bundle", "OUTPUT_HARDLINK", (regular, 2, ["README.md"]))

    # SHA256SUMS.
    digests = ctx["bundle"]["digests"]

    def sums(name: str, kind: str, edit: Any) -> None:
        add(name, kind, ctx["manifest"], lambda raw: validate_manifest(raw, digests), edit)

    def lines(edit: Any) -> Any:
        return lambda raw: b"\n".join(edit(raw.split(b"\n")))

    sums("manifest_not_utf8", "MANIFEST_ENCODING", lambda raw: b"\xff" + raw)
    sums("manifest_no_final_newline", "MANIFEST_LINE", lambda raw: raw[:-1])
    sums("manifest_carriage_return", "MANIFEST_LINE", lambda raw: raw.replace(b"\n", b"\r\n"))
    sums("manifest_short_digest", "MANIFEST_LINE", lambda raw: raw[1:])
    sums("manifest_upper_case", "MANIFEST_LINE", lambda raw: raw[:64].upper() + raw[64:])
    sums("manifest_swapped", "MANIFEST_ORDER", lines(lambda x: [x[1], x[0]] + x[2:]))
    sums("manifest_repeated", "MANIFEST_DUPLICATE", lines(lambda x: [x[0]] + x))
    sums("manifest_dropped", "MANIFEST_FILE_SET", lines(lambda x: x[1:]))
    sums("manifest_wrong_digest", "MANIFEST_DIGEST", lambda raw: (b"0" if raw[:1] != b"0" else b"1") + raw[1:])
    add("vendor_changed", "VENDOR_DIGEST", digests, validate_vendor,
        put(("vendor/counterfactual_harness/gates.py",), "0" * 64))
    add("vendor_missing", "VENDOR_DIGEST", digests, validate_vendor,
        lambda d: {n: x for n, x in d.items() if not n.endswith("/cli.py")})

    # Text and JSON syntax.
    readme = blobs["README.md"]
    add("text_host_path", "TEXT_HOST_PATH", readme, lambda raw: validate_text("README.md", raw),
        lambda raw: raw + b"/" + b"Users/x\n")
    add("text_not_utf8", "TEXT_ENCODING", readme, lambda raw: validate_text("README.md", raw),
        lambda raw: raw + b"\xff\n")
    add("text_no_newline", "TEXT_LINE_END", readme, lambda raw: validate_text("README.md", raw), lambda raw: raw[:-1])
    add("text_em_dash", "TEXT_EM_DASH", readme, lambda raw: validate_text("README.md", raw),
        lambda raw: raw + b"\xe2\x80\x94\n")
    prose = readme.decode("utf-8")
    add("prose_citation_dropped", "PROSE_CITATION", prose, validate_prose,
        lambda s: s.replace("10.5281/zenodo.25244220", "10.5281/zenodo.0"))
    add("prose_fact_changed", "PROSE_FACT", prose, validate_prose, lambda s: s.replace("2,749", "2,748"))
    tiny = blobs["data/k2_fp32_controls.json"]
    add("json_duplicate_key", "JSON_DUPLICATE_KEY", tiny, parse_json, lambda raw: b'{"schema":1,' + raw[1:])
    add("json_binary_number", "JSON_FLOAT", tiny, parse_json, lambda raw: b'{"x":0.5,' + raw[1:])
    add("json_not_a_number", "JSON_CONSTANT", tiny, parse_json, lambda raw: b'{"x":NaN,' + raw[1:])
    add("json_cut_short", "JSON_SYNTAX", tiny, parse_json, lambda raw: raw[:-3] + b"\n")
    add("json_too_deep", "JSON_DEPTH", tiny, parse_json, lambda raw: b"[" * 1000000 + b"\n")
    add("json_no_newline", "JSON_LINE_END", tiny, parse_json, lambda raw: raw[:-1])

    # Source guard.
    for name, short in (("verify_k2_rne_alphabets.py", "verifier"), ("generate_k2_witnesses.py", "generator")):
        source = blobs["src/" + name].decode("utf-8")
        for label, kind, extra in (
            ("division", "GUARD_OPERATOR", "X = 1 / 2"), ("power", "GUARD_OPERATOR", "X = 2 ** 3"),
            ("remainder", "GUARD_OPERATOR", "X = 7 % 3"), ("division_in_place", "GUARD_OPERATOR", "X = 1\nX /= 2"),
            ("binary_literal", "GUARD_CONSTANT", "X = 0.5"), ("clock", "GUARD_IMPORT", "import time"),
            ("random", "GUARD_IMPORT", "import random"), ("alias", "GUARD_IMPORT", "import json as j"),
            ("open_call", "GUARD_NAME", "X = open"), ("getattr_call", "GUARD_NAME", "X = getattr"),
            ("float_call", "GUARD_NAME", "X = float"), ("assertion", "GUARD_NODE", "assert True"),
            ("second_write", "GUARD_WRITE", "ROOT = 1\nX = ROOT.open('xb')"),
            ("open_to_overwrite", "GUARD_WRITE", "ROOT = 1\nX = ROOT.open('wb')"),
            ("rename_method", "GUARD_WRITE", "ROOT = 1\nX = ROOT.replace('README.md')"),
            ("rename_elsewhere", "GUARD_WRITE", "X = os.replace('README.md', 'r4.sh')"),
            ("handle_elsewhere", "GUARD_WRITE", "ROOT = 1\nX = ROOT.write(b'')"),
            ("write_bytes", "GUARD_ATTRIBUTE", "X = Path.write_bytes"),
            ("attribute", "GUARD_ATTRIBUTE", "X = Path.write_text"), ("shadow", "GUARD_SHADOW", "sum = 1"),
            ("module_escape", "GUARD_MODULE", "X = [sys]"), ("format", "GUARD_NODE", "X = f'{1:.3}'"),
        ):
            add("guard_" + short + "_" + label, kind, source, lambda s, n=name: guard_source(n, s),
                lambda s, e=extra: s + "\n" + e + "\n")
    checker = blobs["src/verify_k2_rne_alphabets.py"].decode("utf-8")
    add("guard_loose_json", "GUARD_JSON", checker, lambda s: guard_source("verify_k2_rne_alphabets.py", s),
        lambda s: s + "\nX = json.loads('1')\n")
    add("generator_names_score", "GENERATOR_WRITES_SCORES", blobs["src/generate_k2_witnesses.py"].decode("utf-8"),
        check_generator_scope, lambda s: s + "\nX = 'real_score'\n")

    # Lean text and receipt.
    receipt = blobs["data/k2_lean_axioms_receipt.txt"].decode("utf-8")
    order = validate_receipt(receipt)["names"]

    def lean(name: str, kind: str, file: str, edit: Any) -> None:
        add(name, kind, blobs["lean/" + file].decode("utf-8"), lambda s: validate_lean_file(file, s, order), edit)

    bridge = "RneFreeAlphabet/Bridge.lean"
    for word in ("sorry", "axiom", "Classical", "native_decide", "unsafe", "extern", "set_option", "macro"):
        lean("lean_" + word, "LEAN_TOKEN", bridge, lambda s, w=word: s + "\n" + w + "\n")
    lean("lean_eval", "LEAN_TOKEN", bridge, lambda s: s + "\n#eval 1\n")
    lean("lean_open_comment", "LEAN_COMMENT", bridge, lambda s: s + "\n/- \n")
    lean("lean_outside_import", "LEAN_IMPORT", bridge, lambda s: "import Init.Omega\n" + s)
    lean("lean_module_unlisted", "LEAN_IMPORT", "RneFreeAlphabet.lean",
         lambda s: s.replace("import RneFreeAlphabet.Bridge\n", ""))
    lean("lean_axioms_reordered", "LEAN_AXIOM_ORDER", "VerifyAxioms.lean",
         lambda s: s.replace(order[0], "@").replace(order[1], order[0]).replace("@", order[1]))
    lean("lean_axioms_dropped", "LEAN_AXIOM_ORDER", "VerifyAxioms.lean",
         lambda s: s.replace("#print axioms " + order[-1] + "\n", ""))
    lean("lean_axioms_split_by_comment", "LEAN_AXIOM_ORDER", "VerifyAxioms.lean",
         lambda s: s.replace("#print axioms", "#print ax/- audit -/ioms", 1))
    config = blobs["lean/lakefile.toml"].decode("utf-8")
    add("lean_auto_implicit", "LEAN_AUTO_IMPLICIT", config, validate_lakefile,
        lambda s: s.replace("autoImplicit = false", "autoImplicit = true"))
    add("lean_warnings_allowed", "LEAN_WARNINGS", config, validate_lakefile,
        lambda s: s.replace("-DwarningAsError=true", "-DwarningAsError=false", 1))
    add("lean_extra_option", "LEAN_CONFIG", config, validate_lakefile, lambda s: s + "precompileModules = true\n")
    add("lean_file_edited", "LEAN_PIN", blobs, validate_lean_tree, put(("lean/CheckSignatures.lean",), b"\n"))
    add("receipt_choice", "RECEIPT_AXIOM", receipt, validate_receipt,
        lambda s: s.replace("[propext", "[Classical.choice", 1))
    add("receipt_line_dropped", "RECEIPT_COUNT", receipt, validate_receipt, lambda s: s[s.index("\n'") + 1:])
    add("receipt_line_malformed", "RECEIPT_LINE", receipt, validate_receipt, lambda s: "x" + s)
    add("receipt_bad_exit", "RECEIPT_EXIT_LINE", receipt, validate_receipt,
        lambda s: s.replace("fresh_exit=0", "fresh_exit=1"))
    origin = blobs["data/k2_provenance.json"]
    add("provenance_edited", "PROVENANCE_PIN", origin, validate_provenance,
        lambda raw: raw.replace(b"power of two", b"power of ten"))
    add("provenance_study", "PROVENANCE_STUDY", origin, validate_provenance,
        lambda raw: raw.replace(b"rne-free-alphabet", b"rne-free"))
    add("provenance_extra_key", "PROVENANCE_KEYS", origin, validate_provenance,
        lambda raw: raw.replace(b'"schema"', b'"note": 1, "schema"'))
    add("provenance_null_scope", "PROVENANCE_TYPE", origin, validate_provenance,
        lambda raw: re.sub(rb'"scope": "[^"]*"', b'"scope": null', raw))
    add("provenance_null", "PROVENANCE_KEYS", origin, validate_provenance, lambda raw: b"null\n")
    add("provenance_schema", "PROVENANCE_SCHEMA", origin, validate_provenance,
        lambda raw: raw.replace(b"k2.provenance.v1", b"k2.provenance.v2"))

    # Classification.
    table = doc["k2_classification.json"]

    def cls(name: str, kind: str, path: tuple, value: Any) -> None:
        add(name, kind, table, lambda o: validate_classification(o, ref["sides"]), put(path, value))

    cls("class_schema", "CLASSIFICATION_SCHEMA", ("schema",), "k2.classification.v2")
    cls("class_range", "CLASSIFICATION_RANGE", ("largest_magnitude",), 21)
    add("class_null", "CLASSIFICATION_KEYS", table, lambda o: validate_classification(o, ref["sides"]), nothing)
    cls("class_extra_key", "CLASSIFICATION_KEYS", ("note",), "x")
    for side in ("up", "down"):
        cls(side + "_null", "SIDE_KEYS", (side,), None)
        cls(side + "_rows_null", "SIDE_TYPE", (side, "minimal_obstructions"), None)
        cls(side + "_row_null", "COLLISION_KEYS", (side, "minimal_obstructions", 0), None)
        cls(side + "_word_null", "SIDE_TYPE", (side, "minimal_obstructions", 0, "left"), None)
        cls(side + "_maximal_null", "SIDE_TYPE", (side, "maximal_free", 0), None)
        add(side + "_set_missing", "COLLISION_KEYS", table, lambda o: validate_classification(o, ref["sides"]),
            drop((side, "minimal_obstructions", 0), "set"))
        cls(side + "_sets", "SIDE_SETS", (side, "sets"), bump)
        cls(side + "_free", "SIDE_FREE", (side, "free"), bump)
        cls(side + "_not_free", "SIDE_NOT_FREE", (side, "not_free"), bump)
        cls(side + "_searches", "SIDE_SEARCHES", (side, "direct_searches"), bump)
        cls(side + "_by_size", "SIDE_FREE_BY_SIZE", (side, "free_by_size", 2), bump)
        cls(side + "_minimal_by_size", "SIDE_MINIMAL_BY_SIZE", (side, "minimal_by_size", 1), bump)
        cls(side + "_minimal_set", "SIDE_MINIMAL", (side, "minimal_obstructions", 0, "set", 1), bump)
        cls(side + "_pattern_label", "SIDE_MINIMAL", (side, "minimal_obstructions", 3, "patterns", 0), bump)
        cls(side + "_quartet_dropped", "SIDE_MINIMAL", (side, "minimal_obstructions"), lambda v: v[:-1])
        cls(side + "_maximal_dropped", "SIDE_MAXIMAL", (side, "maximal_free"), lambda v: v[1:])
        cls(side + "_needed_example", "SIDE_NEEDED", (side, "needed_rule_examples", 0, 0), bump)

    def pair(name: str, kind: str, up: bool, edit: Any) -> None:
        row = table["up" if up else "down"]["minimal_obstructions"][-1]
        add(name, kind, row, lambda r: validate_collision(r, up), edit)

    for up, tag in ((True, "up"), (False, "down")):
        pair(tag + "_word_reordered", "COLLISION_MAPS_DIFFER", up, put(("left",), lambda w: sorted(w)))
        pair(tag + "_word_copied", "COLLISION_SAME_WORD", up, lambda r: dict(r, left=r["right"]))
        pair(tag + "_foreign_letter", "COLLISION_LETTER", up, put(("left", 0), 2 if up else -2))
        pair(tag + "_letter_added", "COLLISION_SUM", up, put(("left",), lambda w: w + [w[0]]))
        pair(tag + "_boolean_letter", "COLLISION_TYPE", up, put(("left", 0), True))
        pair(tag + "_null_word", "COLLISION_TYPE", up, put(("right",), None))
        pair(tag + "_null_letter", "COLLISION_TYPE", up, put(("left", 0), None))
        pair(tag + "_null_pair", "COLLISION_KEYS", up, nothing)
        pair(tag + "_missing_set", "COLLISION_KEYS", up, drop((), "set"))
        pair(tag + "_unused_letter", "COLLISION_UNUSED_LETTER", up, put(("set",), lambda s: s + [11]))
        pair(tag + "_extra_key", "COLLISION_KEYS", up, put(("note",), 1))

    # The family {a, 2a}, mixed signs, predicted words.
    double = doc["k2_double_family.json"]

    def dbl(name: str, kind: str, path: tuple, value: Any) -> None:
        add(name, kind, double, lambda o: validate_double(o, ref["double"]), put(path, value))

    dbl("double_schema", "DOUBLE_SCHEMA", ("last_length",), 127)
    dbl("double_count_10", "DOUBLE_CLASSES", ("classes", 10), "859")
    dbl("double_count_128", "DOUBLE_CLASSES", ("classes", 128), lambda v: v[:-1] + "9")
    dbl("double_count_type", "DOUBLE_TYPE", ("classes", 3), 8)
    dbl("double_classes_null", "DOUBLE_TYPE", ("classes",), None)
    dbl("double_sizes_null", "DOUBLE_TYPE", ("class_sizes", 4), None)
    add("double_null", "DOUBLE_KEYS", double, lambda o: validate_double(o, ref["double"]), nothing)
    dbl("double_after_a", "DOUBLE_CLASSES_AFTER_A", ("classes_after_a", 10), "758")
    dbl("double_class_size", "DOUBLE_CLASS_SIZES", ("class_sizes", 10, 3, 0), bump)
    dbl("double_extra_key", "DOUBLE_KEYS", ("note",), 1)
    mixed = doc["k2_mixed_pairs.json"]

    def mix(name: str, kind: str, path: tuple, value: Any) -> None:
        add(name, kind, mixed, lambda o: validate_mixed(o, ref["mixed"]), put(path, value))

    mix("mixed_schema", "MIXED_SCHEMA", ("schema",), "k2")
    mix("mixed_drift", "MIXED_ROW", ("rows", 68, 2), bump)
    mix("mixed_threshold", "MIXED_ROW", ("rows", 500, 3), bump)
    mix("mixed_repetitions", "MIXED_ROW", ("rows", 1023, 4), bump)
    mix("mixed_length", "MIXED_ROW", ("rows", 0, 5), bump)
    mix("mixed_row_dropped", "MIXED_ROW_COUNT", ("rows",), lambda v: v[:-1])
    mix("mixed_rows_null", "MIXED_TYPE", ("rows",), None)
    mix("mixed_row_null", "MIXED_TYPE", ("rows", 7), None)
    mix("mixed_boolean", "MIXED_TYPE", ("rows", 0, 0), True)
    add("mixed_null", "MIXED_KEYS", mixed, lambda o: validate_mixed(o, ref["mixed"]), nothing)
    mix("mixed_columns", "MIXED_COLUMNS", ("columns", 0), "b")
    predicted = doc["k2_fp32_controls.json"]

    def ctl(name: str, kind: str, path: tuple, value: Any) -> None:
        add(name, kind, predicted, lambda o: validate_controls(o, ref["oracle"]), put(path, value))

    ctl("control_schema", "CONTROLS_SCHEMA", ("schema",), "k2")
    ctl("control_list_null", "CONTROLS_TYPE", ("controls",), None)
    ctl("control_row_null", "CONTROLS_TYPE", ("length_ten_rows", 0), None)
    add("control_null", "CONTROLS_KEYS", predicted, lambda o: validate_controls(o, ref["oracle"]), nothing)
    ctl("control_bits", "CONTROLS_BITS", ("controls", 0, "left_bits"), flip_hex)
    ctl("control_seed", "CONTROLS_BITS", ("controls", 4, "seed"), bump)
    ctl("control_count_858", "CONTROLS_COUNTS", ("length_ten_rows", 3, "step_2"), bump)
    ctl("control_count_757", "CONTROLS_COUNTS", ("length_ten_rows", 3, "step_4"), bump)

    # The live hardware record. Each arm and each kind of field gets its own flipped bit.
    live = doc["k2_m1max_fp32_witness.json"]

    def hw(name: str, kind: str, path: tuple, value: Any) -> None:
        add(name, kind, live, lambda o: validate_hardware(o, ref["oracle"]), put(path, value))

    for arm in ARMS:
        hw("bit_flip_pair_" + arm, "HARDWARE_PAIR_BITS", ("pairs", 1, arm, "left"), flip_hex)
        hw("bit_flip_equal_pair_" + arm, "HARDWARE_PAIR_BITS", ("pairs", 9, arm, "right"), flip_hex)
        hw("distinct_rows_" + arm, "HARDWARE_PANEL_DISTINCT", ("word_panels", 3, "distinct_rows", arm), bump)
        hw("digest_" + arm, "HARDWARE_PANEL_DIGEST", ("word_panels", 4, "sha256", arm), flip_hex)
    for arm in ARMS[:2]:
        hw("bit_flip_panel_" + arm, "HARDWARE_PANEL_BITS", ("word_panels", 6, arm, 1023), flip_hex)
        hw("panel_row_dropped_" + arm, "HARDWARE_PANEL_BITS", ("word_panels", 0, arm), lambda v: v[:-1])
    hw("sum_first_flip", "HARDWARE_PAIR_BITS", ("pairs", 0, "apple7_metal_add", "sum_first"), flip_hex)
    hw("seed_bits_flip", "HARDWARE_PAIR_INPUT", ("pairs", 4, "seed_bits"), flip_hex)
    hw("pair_word_changed", "HARDWARE_PAIR_INPUT", ("pairs", 7, "left", 0), bump)
    hw("pair_dropped", "HARDWARE_PAIR_COUNT", ("pairs",), lambda v: v[:-1])
    hw("panel_seed_changed", "HARDWARE_PANEL_INPUT", ("word_panels", 2, "seeds", 0), bump)
    hw("panel_dropped", "HARDWARE_PANEL_COUNT", ("word_panels",), lambda v: v[1:])
    hw("other_chip", "HARDWARE_IDENTITY", ("hardware", "chip"), "Apple M2 Max")
    hw("fpcr_not_default", "HARDWARE_IDENTITY", ("hardware", "fpcr"), 1 << 24)
    hw("fast_math_flag", "HARDWARE_BUILD", ("build", "flags", 2), "-ffast-math")
    hw("fast_metal_math", "HARDWARE_BUILD", ("build", "metal_math_mode"), "fast")
    hw("untested_arm_claimed", "HARDWARE_ARMS", ("arms", "amx"), "executed")
    hw("hardware_schema", "HARDWARE_SCHEMA", ("schema",), "k2")
    for field in ("hardware", "build", "arms", "pairs", "word_panels"):
        hw("hardware_null_" + field, "HARDWARE_TYPE", (field,), None)
    hw("hardware_null_pair", "HARDWARE_TYPE", ("pairs", 2), None)
    hw("hardware_null_panel", "HARDWARE_TYPE", ("word_panels", 2), None)
    hw("hardware_null_words", "HARDWARE_PAIR_BITS", ("pairs", 2, ARMS[0]), None)
    hw("hardware_null_rows", "HARDWARE_PANEL_BITS", ("word_panels", 2, ARMS[0]), None)
    add("hardware_missing_seeds", "HARDWARE_PAIR_KEYS", live, lambda o: validate_hardware(o, ref["oracle"]),
        drop(("pairs", 0), "seeds"))
    add("hardware_null", "HARDWARE_KEYS", live, lambda o: validate_hardware(o, ref["oracle"]), nothing)
    hw("hardware_extra_key", "HARDWARE_KEYS", ("timing",), 1)

    # Heuristics replaced by constants, and by one that survives.
    frames = ctx["facts"]["frames"]
    decoys = decoy_table()
    for name in SLICES:

        def ran(fn: Any, n: str = name) -> dict:
            return validate_decoy(run_decoy(n, fn, frames[n]))

        add("decoy_always_no_" + name, "DECOY_NEVER_SAYS_YES", decoys[name], ran, lambda f: lambda x, y: False)
        add("decoy_always_yes_" + name, "DECOY_NEVER_SAYS_NO", decoys[name], ran, lambda f: lambda x, y: True)
    add("decoy_is_exact", "DECOY_SURVIVES", decoys["triple_traps"],
        lambda f: validate_decoy(run_decoy("triple_traps", f, frames["triple_traps"])), lambda f: is_free)
    add("decoy_never_called", "DECOY_NOT_RUN", ctx["facts"]["decoys"]["order_traps"], validate_decoy,
        put(("calls",), 0))

    # Gates. The identity in place of a symmetry must bring the vendored score to exactly zero.
    harness = ctx["harness"]
    facts = {k: v for k, v in ctx["facts"].items() if k != "frames"}
    stand_ins = [("identity_for_" + name, name, keep) for name in arm_table()]
    stand_ins.append(("reversal_left_out", "word_reversal", negate_only))
    stand_ins.append(("negation_left_out", "word_reversal", lambda w, _: w[::-1]))
    for label, name, wrong in stand_ins:
        test, move = arm_table()[name]

        def scored(fn: Any, n: str = name, t: Any = test) -> dict:
            arms = dict(facts["arms"])
            arms[n] = t(fn)
            require(arms[n][0] in (0, arms[n][1]), "ARM_PARTLY_HELD", n)
            return grade(build_verdict(dict(facts, arms=arms)), harness)

        add(label, "GATE_EQUIVARIANCE", move, scored, lambda f, w=wrong: w)

    def gate(name: str, kind: str, path: tuple, value: Any) -> None:
        add(name, kind, ctx["verdict"], lambda v: grade(v, harness), put(path, value))

    gate("gate_decoy_survives", "GATE_DECOY", ("gates", "decoy_collapse", "decoy_score"), "1/2")
    gate("gate_control_missed", "GATE_POSITIVE_CONTROL", ("gates", "positive_control", "control_score"), "8/9")
    gate("gate_frame_lost", "GATE_FRAME_PARITY", ("gates", "frame_parity", "actual_count"), lambda v: v - 1)
    gate("gate_arm_missing", "GATE_EQUIVARIANCE", ("gates", "equivariance", "perturbed_scores"),
         lambda v: {k: x for k, x in v.items() if k != "sign_flip"})
    gate("gate_slice_lowered", "GATE_SCORE", ("slices", 0, "raw"), "1/2")
    shipped = blobs[VERDICT_NAME]
    add("verdict_edited", "VERDICT_CONTENT", shipped, lambda raw: validate_shipped_verdict(raw, ctx["verdict"]),
        lambda raw: raw.replace(b'"raw":"1"', b'"raw":"2"', 1))
    add("verdict_spaced", "VERDICT_BYTES", shipped, lambda raw: validate_shipped_verdict(raw, ctx["verdict"]),
        lambda raw: raw.replace(b":", b": ", 1))
    prior = lambda raw: validate_prior_verdict(raw, ctx["verdict"])
    add("prior_verdict_null", "VERDICT_SHAPE", shipped, prior, lambda raw: b"null\n")
    add("prior_verdict_boolean", "VERDICT_SHAPE", shipped, prior, lambda raw: raw.replace(b"1379", b"true", 1))
    add("prior_verdict_extra_key", "VERDICT_SHAPE", shipped, prior, lambda raw: b'{"x":1,' + raw[1:])
    return rows


def run_faults(root: Path) -> dict:
    """Plants every fault in memory. Each check must accept the clean copy and refuse the edited one by name."""
    _, ctx = verify(root)
    results = []
    clean = 0
    for name, kind, base, check, edit in fault_rows(ctx):
        try:
            check(copy.deepcopy(base))
        except VerifyError as exc:
            raise VerifyError("CLEAN_COPY_REFUSED", name + " " + exc.kind) from None
        clean += 1
        planted = edit(copy.deepcopy(base))
        caught = ""
        try:
            check(planted)
        except VerifyError as exc:
            caught = exc.kind
        require(caught == kind, "FAULT_MISSED", name + " gave " + (caught or "nothing") + " instead of " + kind)
        results.append({"name": name, "kind": kind})
    require(len({r["name"] for r in results}) == len(results), "FAULT_NAMES")
    return {"schema": "k2.fault_report.v1", "status": "PASS", "faults_total": len(results),
            "faults_caught": len(results), "clean_copies_accepted": clean,
            "distinct_kinds": len({r["kind"] for r in results}), "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Exact verifier for the K2 study. Reads only, except --emit-verdict.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fault-test", action="store_true", help="plant faults in memory and list what caught them")
    modes.add_argument("--emit-verdict", action="store_true", help="recompute data/k2_verdict.json and write it")
    args = parser.parse_args()
    try:
        if args.fault_test:
            report = run_faults(ROOT)
        elif args.emit_verdict:
            report = emit_verdict(ROOT)
        else:
            report = verify(ROOT)[0]
    except VerifyError as exc:
        sys.stdout.write(pretty({"status": "FAIL", "kind": exc.kind, "message": exc.message}))
        return 1
    except Exception as exc:
        kind = "FILE_ACCESS" if isinstance(exc, OSError) else "UNEXPECTED"
        sys.stdout.write(pretty({"status": "FAIL", "kind": kind, "message": type(exc).__name__}))
        return 1
    sys.stdout.write(pretty(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
