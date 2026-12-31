"""Integer-only stdlib verifier. The optional neural check is an isolated child."""
import ast
from collections import Counter
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.update(CUDA_VISIBLE_DEVICES="", WEIGHTS="0", PYTHONDONTWRITEBYTECODE="1")
import causal_span_tokenizer as tok
from arms_spec import ARMS, BLOCK, D, LENGTHS, PRIMARY, SEEDS, STEPS, budget
from benchmark_gen import BRANCHES, Output, archive, frozen, generated, manifest, names, pairs, phrase
from diagnostic_replay import DEPLOYED, ORACLE, anti_game, cells, gates, historical, replay
from graph_ledger import Event, Ledger, Read, SLOTS
from telemetry import integrate


class Invariant(ValueError):
    pass


def check(ok, label):
    if not ok:
        raise Invariant(label)


def invalid(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise Invariant(label)


def tokenizer():
    check(tok.MAX_WORD == 16 and tok.WINDOW == 160, "bounds")
    sample = b"Maya is not Ali's mentor."
    items = list(tok.stream(sample))
    check(bytes(b for b, _ in items) == sample, "byte fidelity")
    check([(i, tuple(p)) for i, (_, p) in enumerate(items) if p] == [
        (4, (4, "Maya", "", (0, 4))), (7, (7, "", "is", (5, 7))),
        (11, (11, "", "not", (8, 11))), (15, (15, "Ali", "", (12, 15))),
        (17, (17, "", "s", (16, 17))), (24, (24, "", "mentor", (18, 24)))], "closed spans")
    for mode in tok.MODES:
        ws = tok.inputs(sample, mode)
        check([sample[a:b].decode() for _, a, b, _ in ws] == [w for w, *_ in ws], "copy positions")
        check([t for *_, t in ws] == {"byte": [0]*6, "pool": [1]*6, "typed": [2,3,3,2,3,3]}[mode],
              "mode separation")
    check(not any(p for _, p in tok.stream(b"Future")), "premature flush")
    check(not any(p for _, p in tok.stream(b"A"*17+b".")), "overflow")
    check(not any(p for _, p in tok.stream(sample, "byte")), "ordinary arm")
    scanner = tok.Scanner()
    for _ in range(4096):
        scanner.step(65)
    check(len(scanner.buf) <= 16 and scanner.step(32) is None, "finite state")
    scanner.offset = 2**64-1
    invalid(lambda: scanner.step(33), "counter wrap")
    def source():
        for b in b"Z.":
            yield b
        raise Invariant("future byte consumed")
    check(len(list(itertools.islice(tok.stream(source()), 2))) == 2, "single pass")
    check(tok.prefix_causality_test(), "suffix invariance")
    for data in (next(frozen(SEEDS[0]))[0].text, generated(SEEDS[-1], 16384, 3, "cross_update").text):
        left = list(tok.stream(data))
        for i in (1, 37, 4095, len(data)//2, len(data)-2):
            check(left[:i] == list(tok.stream(data[:i]+b"other!"))[:i], "real prefix")


def hygiene():
    exact = ["graph_ledger", "causal_span_tokenizer", "diagnostic_replay", "arms_spec",
             "benchmark_gen", "verify_stage1_harness"]
    for module in exact:
        tree = ast.parse((ROOT / (module+".py")).read_text())
        check(not any(isinstance(n, ast.Assert) or
                      isinstance(n, ast.Constant) and type(n.value) is float for n in ast.walk(tree)), "exact code")
    held = set()
    dev = set()
    for seed in SEEDS:
        held.update(names(seed, "ood"))
        dev.update(names(seed, "train"))
        for row in archive()[str(seed)]["train"]:
            dev.update((row[4], row[6]))
        for entry in archive()[str(seed)]["episodes"]:
            for _, a, r, b in entry["labels"].values():
                held.update((a, b))
    check(len(held) >= 3000 and not held & dev, "entity disjointness")
    check(tuple(inspect.signature(tok.stream).parameters) == ("data", "mode"), "no side argument")
    allow = {"causal_span_tokenizer": {"itertools", "json", "re", "time", "tracemalloc", "typing"},
             "reader": {"itertools", "time", "typing", "torch", "arms_spec",
                        "causal_span_tokenizer", "graph_ledger"}}
    for module, permitted in allow.items():
        text = (ROOT / (module+".py")).read_text()
        tree = ast.parse(text)
        check(not any(w in text for w in held), "held literal")
        for n in ast.walk(tree):
            if isinstance(n, (ast.ImportFrom, ast.Import)):
                libs = [n.module] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names]
                check(all(lib.split(".")[0] in permitted for lib in libs), "inference import")
            if isinstance(n, (ast.Name, ast.arg, ast.Attribute)):
                ident = n.id if isinstance(n, ast.Name) else n.arg if isinstance(n, ast.arg) else n.attr
                check(ident not in {"eval", "exec", "open", "__import__", "compile", "labels", "chain",
                                    "target", "kinds", "gold", "offsets", "REL", "archive"}, "side channel")
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                check(n.value.lower() not in ("mentor", "partner", "friend"), "relation lookup")
    read = (ROOT / "reader.py").read_text()
    check("is_causal=True" in read and "is_causal=causal" in read and read.count("attention(q, k, v, True)") == 2,
          "causal attention")
    check("stride = 1 if net.spec.feedback" in read and read.index("snaps = [tab.snapshot()]")
          < read.index("net.heads(") < read.index("tab.apply(event)"), "feedback order")
    check("tab = Ledger() if net.spec.graph else None" in read, "graph separation")


def ledger():
    check(SLOTS == 32, "capacity")
    t = Ledger()
    edge = Event("WRITE", "Alpha", 0, "Beta", 2)
    check(t.apply(edge).effect == "INSERTED", "insert")
    check(t.apply(edge._replace(o="Gamma")).old == "Beta" and t.get("Alpha", 0) == "Gamma", "correction")
    t.apply(edge._replace(r=1))
    before = t.snapshot()
    for op in ("ABSTAIN", "REJECT"):
        check(t.apply(edge._replace(op=op)).effect == op and t.snapshot() == before, "veto")
    check(t.apply(Event("WRITE")).effect == "INVALID", "absent operand")
    check(t.apply(edge._replace(op="RETRACT")).old == "Gamma" and not t.get("Alpha", 0)
          and t.get("Alpha", 1) == "Beta", "delete by key")
    check(t.apply(edge._replace(op="RETRACT")).effect == "MISSING", "delete twice")
    invalid(lambda: t.apply(Event("PATCH")), "op validation")
    invalid(lambda: t.read("X", ()), "empty chain")
    invalid(lambda: t.read("X", (1,)*5), "five hops")
    t = Ledger()
    for i in range(32):
        t.apply(edge._replace(s="X"+chr(65+i//26)+chr(65+i%26)))
    check(len(t.rows) == 32 and t.apply(edge._replace(confidence=1)).effect == "LOW", "priority admission")
    check(t.apply(edge).evicted == ("XAA", 0, "Beta") and len(t.rows) == 32, "oldest tie")
    t.apply(edge._replace(s="XAF", confidence=0))
    check(t.apply(edge._replace(s="Other")).evicted == ("XAF", 0, "Beta"), "weakest slot")
    path = (("Aa", 0, "Bb"), ("Bb", 1, "Cc"), ("Cc", 2, "Dd"), ("Dd", 1, "Ee"))
    for h in range(1, 5):
        required = path[:h]
        rs = tuple(r for _, r, _ in required)
        for missing in range(h+1):
            t = Ledger()
            for j, e in enumerate(required, 1):
                if j != missing:
                    t.apply(Event("WRITE", *e))
            want = "" if missing else required[-1][-1]
            check(t.read("Aa", rs, required) == Read(want, missing), "first broken")
            if missing:
                t.apply(Event("WRITE", *required[missing-1][:2], "Wrong"))
                check(t.read("Aa", rs, required).first_broken == missing, "wrong destination")
    t = Ledger()
    for e in (("Aa", 0, "Wrong"), ("Wrong", 1, "Cc")):
        t.apply(Event("WRITE", *e))
    check(t.read("Aa", (0, 1), path[:2]) == Read("Cc", 1), "rejoining path")


def stimuli():
    check(LENGTHS == (4096, 8192, 16384) and SEEDS == (24017, 24043, 24089), "grid")
    ops = {"affirmative": "WRITE", "negated": "REJECT", "hypothetical": "REJECT", "quoted": "REJECT",
           "ambiguous": "ABSTAIN", "retracted": "RETRACT", "cross_retract": "RETRACT", "cross_update": "WRITE"}
    check(set(BRANCHES) == set(ops) | {"clean"}, "branch coverage")
    for held in (True, False):
        other = {phrase("X", 1, "Y", not held, i) for i in range(3)}
        check(not other & {phrase("X", 1, "Y", held, i) for i in range(3)}, "syntax overlap")
    for seed in SEEDS:
        pair = list(pairs(seed))
        check(len({e.triple for _, e in pair}) == 1 and [e.op for _, e in pair] ==
              ["WRITE", "REJECT", "REJECT", "REJECT", "RETRACT"], "pair labels")
        for size in LENGTHS:
            for trial in range(8):
                triples = set()
                for branch in BRANCHES:
                    c = generated(seed, size, trial, branch)
                    lines = list(tok.clauses(c.text))
                    check(len(c.chain) == trial%4+1 and len(c.text) == size and len(lines)==len(c.labels)+1
                          and len(c.kinds)==len(c.labels) and c.kinds.count("fact")==16, "fixture geometry")
                    check(b"".join(lines) == c.text and lines[-1].endswith(b"?"), "unlabelled framing")
                    check(replay(c, Output(c.labels, c.query))[1]["chain_correct"] == 1, "reachable target")
                    if branch != "clean":
                        e = c.labels[-1]
                        check(e.op == ops[branch], "polarity")
                        if branch in BRANCHES[1:6]:
                            triples.add(e.triple)
                        if branch.startswith("cross"):
                            mentions = [i for i, x in enumerate(c.labels[:-1]) if x.r == 0 and x.op == "WRITE"]
                            check(len(mentions)==2 and c.labels[mentions[1]].s == e.s
                                  and e.s.encode() not in b"".join(lines[:-1])[-tok.WINDOW:]
                                  and sum(map(len, lines[mentions[1]+1:-2])) > tok.WINDOW, "delayed antecedent")
                check(len(triples)==1, "minimal pair operands")


def factorial():
    c = generated(SEEDS[0], 4096, 1, "clean")
    bad = list(c.labels)
    a, b = [next(i for i, e in enumerate(c.labels) if e.triple == x) for x in c.chain]
    bad[a] = bad[a]._replace(o="Other")
    bad[b] = bad[b]._replace(op="REJECT")
    out = Output(tuple(bad), c.query)
    rows = {k: (tag, m) for k, tag, (_, m) in cells(c, out)}
    check(set(rows) == {"actual_locked", "annotated_locked", "actual_annotated", "annotated_annotated"}, "cells")
    for k, (tag, m) in rows.items():
        check(tag == ("ACTUAL_LOCKED" if k == "actual_locked" else "ORACLE_CEILING_ONLY"), "oracle tag")
        check(m["correct"] == int(k == "annotated_annotated"), "intervention")
        check(m["exact"] == (16 if k.startswith("annotated") else 15), "operand axis")
        check(m["writes"] == (15 if k.endswith("locked") else 16), "decision axis")
    m = rows["actual_locked"][1]
    check((m["bound"],m["gate_given_bound"],m["write_ok"],m["required"]) == (15,14,14,16), "denominators")
    check(rows["annotated_locked"][1]["first_link2"] == 1 and m["first_link1"] == 1, "diagnosis")
    locked = tuple("REJECT" for _ in c.labels)
    check(next(cells(c, Output(c.labels, c.query), locked))[2][1]["correct"] == 0, "common gate")
    for policy in ("gold", "ABSTAIN", "REJECT", "WRITE", "RETRACT", "false_delete", "wrong_delete"):
        pool = Counter()
        for branch in BRANCHES:
            c = generated(SEEDS[0], 4096, 3, branch)
            def alter(e):
                if policy == "gold":
                    return e
                if policy in ("false_delete", "wrong_delete"):
                    return e._replace(op="RETRACT") if e.op == ("REJECT" if policy == "false_delete" else "WRITE") else e
                return e._replace(op=policy)
            pool.update(replay(c, Output(tuple(map(alter, c.labels)), c.query))[1])
        if policy == "false_delete":
            check(pool["negative_to_retract"] == pool["false_commits"] == pool["negatives"] == 3,
                  "destructive negative proposals")
        check(anti_game(pool) == (policy == "gold") and gates(pool, True) == (policy == "gold"), "gaming")
    m = Counter(required=100, write_ok=80, negatives=100, rejected=90, false_commits=3, current_to_retract=3)
    check(anti_game(m) and not gates(m, True), "edit gate")
    for field, value in (("write_ok",79),("rejected",89),("false_commits",4),("current_to_retract",4)):
        check(not anti_game(Counter(dict(m, **{field:value}))), "threshold")
    check(not anti_game(Counter()), "empty gate")


def parity():
    check((D, STEPS, BLOCK)==(64,384,32) and len(PRIMARY) == 7, "training budget")
    expected = (("byte","head"), ("typed","head"), ("byte","local"), ("typed","local"),
                ("typed","local"), ("typed","full"), ("byte","head"), ("pool","head"))
    check(tuple((a.mode,a.mixer) for a in ARMS.values())==expected, "factorial definitions")
    check([k for k,a in ARMS.items() if a.feedback]==["3b"] and [k for k,a in ARMS.items() if not a.graph]==["B"],
          "baseline wiring")
    for d in (16,64):
        counts = {budget(name,d) for name in ARMS if name!="B"}
        check(counts == {26*d*d+283*d+10}, "parameter parity")
    check(integrate([(1, 20), (4, 40), (9, 40)]) == 580, "NVML units")
    invalid(lambda: integrate([(1, 20), (1, 40)]), "NVML monotonicity")


def promotion():
    from run_gpu_stage1 import verdict
    rows = {}
    for seed in SEEDS:
        row = rows[str(seed)] = {}
        for name in PRIMARY:
            row[name] = {}
            for unit in ["102/16384"] + [f"ood/{n}" for n in LENGTHS]:
                count = 120 if unit.startswith("102") else 72
                value = 40 if name == "0" else 50
                row[name][unit] = dict(
                    metrics=Counter(queries=count, correct=value, chain_correct=value, required=10,
                                    write_ok=10, negatives=5, rejected=5, corrections=4, corrected=4,
                                    retractions=4, deleted_live=4, ambiguous=1, abstained=1,
                                    cross_ok=5 if name == "3b" else 4),
                    runtime=Counter(wall_ns=100, peak_bytes=2**20, twice_pj=100, system_uj=120))
    check(all(v["advance"] for v in verdict(rows).values()), "positive promotion control")
    for field, value in (("system_uj",0), ("twice_pj",0), ("peak_bytes",2**31), ("wall_ns",111),
                         ("correct",40), ("chain_correct",40), ("cross_ok",4), ("corrected",0),
                         ("abstained",0), ("deleted_live",0), ("current_to_retract",2)):
        row = rows["24043"]["3b"]["ood/4096"]
        counter = row["runtime"] if field in row["runtime"] else row["metrics"]
        old = counter[field]
        counter[field] = value
        check(not verdict(rows)["3b"]["advance"], "fail closed "+field)
        counter[field] = old


def evidence():
    check(manifest() == json.loads((ROOT / "fixtures/splits.json").read_bytes()), "split drift")
    from binding_census import census
    raw = census()
    check(raw == json.loads((ROOT / "fixtures/binding102.json").read_bytes()), "binding census")
    check([raw["all"][k] for k in ("absent", "read", "exact", "other", "reversed")] ==
          [464,40,648,0,0], "raw pointer outputs")
    hist = historical()
    check(hist["actual_locked"]["branches"]["clean"]["cause_binding"] == 48, "historical first cause")
    check(hist == json.loads((ROOT / "fixtures/replay102.json").read_bytes()), "historical tape")
    totals = [(x["all"]["correct"], x["all"]["chain_correct"], x["branches"]["clean"]["correct"])
              for x in hist.values()]
    check(totals == [(121,111,24),(135,120,24),(307,303,67),(360,360,72)], "archived counts")


def smoke():
    exe = os.environ.get("TORCH_PYTHON", "python3")
    result = subprocess.run([exe, "-I", "-B", "-W", "error", str(ROOT / "run_gpu_stage1.py"), "--smoke-cpu"],
                            capture_output=True, timeout=240)
    check(result.returncode == 0 and not result.stderr, "smoke child "+result.stderr.decode()[-600:])
    check(json.loads(result.stdout) == dict(arms=list(ARMS), banks=["102","ood"], finite=True,
          train_steps=2, nvml="stub", weights=0, device="cpu"), "smoke receipt")


TESTS = {f.__name__: f for f in (tokenizer, hygiene, ledger, stimuli, factorial, parity, promotion, evidence, smoke)}
if __name__ == "__main__":
    selected = sys.argv[1:] or list(TESTS)
    try:
        for section in selected:
            TESTS[section]()
    except Invariant as e:
        print("REJECT", section, str(e))
        sys.exit(7)
    print("PASS", *selected)
