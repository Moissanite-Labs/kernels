"""Execute source mutants in separate directories. Crashes never count as kills."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
# section, module, unique original expression, substituted faulty expression
MUTANTS = [
    ("tokenizer", "causal_span_tokenizer", "for b in data:", "for b in list(data):"),
    ("tokenizer", "causal_span_tokenizer", "yield b, scanner.step(b)", "yield b, scanner.step(b if b != 65 else 97)"),
    ("tokenizer", "causal_span_tokenizer", "if self.buf and not self.overflow:", "if self.buf:"),
    ("tokenizer", "causal_span_tokenizer", "i-len(w), i", "i-len(w)+1, i"),
    ("tokenizer", "causal_span_tokenizer", "name = w[0].isupper()", "name = False"),
    ("tokenizer", "causal_span_tokenizer", "1 if mode == \"pool\" else 2", "2 if mode == \"pool\" else 1"),
    ("tokenizer", "causal_span_tokenizer", "self.offset >= MAX_POSITION", "self.offset > MAX_POSITION"),
    ("tokenizer", "causal_span_tokenizer", "if len(self.buf) < MAX_WORD:", "if True:"),
    ("hygiene", "causal_span_tokenizer", "import itertools", "import itertools\nfrom benchmark_gen import archive"),
    ("hygiene", "causal_span_tokenizer", "w = self.buf.decode", "gold = {'Jjab ar'.replace(' ',''):0}\n            w = self.buf.decode"),
    ("hygiene", "causal_span_tokenizer", "w[0].isupper()", "w in {'Jjabas'}"),
    ("hygiene", "causal_span_tokenizer", "def stream(data, mode=\"typed\")", "def stream(data, mode=\"typed\", offsets=None)"),
    ("hygiene", "reader", "if query:", "if 'mentor' in candidates or query:"),
    ("hygiene", "reader", "is_causal=True", "is_causal=False"),
    ("hygiene", "reader", "stride = 1 if net.spec.feedback", "stride = 2 if net.spec.feedback"),
    ("hygiene", "reader", "tab = Ledger() if net.spec.graph else None", "tab = Ledger()"),
    ("ledger", "graph_ledger", "SLOTS = 32", "SLOTS = 31"),
    ("ledger", "graph_ledger", 'if e.op == "RETRACT":', 'if False:'),
    ("ledger", "graph_ledger", 'if e.op in ("REJECT", "ABSTAIN"):', 'if e.op == "ABSTAIN":'),
    ("ledger", "graph_ledger", 'if e.op in ("REJECT", "ABSTAIN"):', 'if e.op == "REJECT":'),
    ("ledger", "graph_ledger", "if not e.valid():", "if False:"),
    ("ledger", "graph_ledger", "if not old:", "if not old or old != e.o:"),
    ("ledger", "graph_ledger", "self.rows[k] = e.o,", "self.rows[k] = old or e.o,"),
    ("ledger", "graph_ledger", "if e.confidence < ", "if e.confidence > "),
    ("ledger", "graph_ledger", "low = min(", "low = max("),
    ("ledger", "graph_ledger", "first or j)", "first or j+1)"),
    ("ledger", "graph_ledger", "enumerate(relations, 1)", "enumerate(relations[:-1], 1)"),
    ("ledger", "graph_ledger", "first = first or j", "first = 0"),
    ("ledger", "graph_ledger", "<= 4 or any", "<= 5 or any"),
    ("stimuli", "benchmark_gen", 'op = "REJECT"', 'op = "WRITE" if branch == "negated" else "REJECT"'),
    ("stimuli", "benchmark_gen", 'op, target = "RETRACT", ""', 'op, target = "REJECT", old'),
    ("stimuli", "benchmark_gen", 'op = "ABSTAIN"', 'op = "REJECT"'),
    ("stimuli", "benchmark_gen", "if branch == \"retracted\":", "if False:"),
    ("hygiene", "benchmark_gen", 'else "jklmnp"', 'else "bcdfgh"'),
    ("factorial", "diagnostic_replay", 'ORACLE = "ORACLE_CEILING_ONLY"', 'ORACLE = "ACTUAL_LOCKED"'),
    ("factorial", "diagnostic_replay", 'if operands == "actual" else case.labels', "if True else case.labels"),
    ("factorial", "diagnostic_replay", 'if decisions == "locked" else tuple', "if True else tuple"),
    ("factorial", "diagnostic_replay", 'm["write_ok"] += exact and wrote', 'm["write_ok"] += wrote'),
    ("factorial", "diagnostic_replay", "return (m[\"required\"] > 0", "return True or (m[\"required\"] > 0"),
    ("factorial", "diagnostic_replay", '100*m["write_ok"] >= 80*m["required"]', "True"),
    ("factorial", "diagnostic_replay", '100*m["rejected"] >= 90*m["negatives"]', "True"),
    ("factorial", "diagnostic_replay", '100*m["false_commits"] <= 3*m["negatives"]', "True"),
    ("factorial", "diagnostic_replay", '100*m["current_to_retract"] <= 3*m["required"]', "True"),
    ("factorial", "diagnostic_replay", 'p.op in ("WRITE", "RETRACT")', 'p.op == "WRITE"'),
    ("parity", "arms_spec", '8*d*d if a.mixer', '7*d*d if a.mixer'),
    ("parity", "arms_spec", 'feedback=True', 'feedback=False'),
    ("parity", "arms_spec", 'graph=False', 'graph=True'),
    ("parity", "telemetry", "area += (b-a)*(p+q)", "area += (b-a)*p"),
    ("promotion", "run_gpu_stage1", 'a["chain_correct"] > b["chain_correct"]', 'True'),
    ("promotion", "run_gpu_stage1", 'if name == "3b" and unit.startswith("ood"):', 'if False:'),
    ("promotion", "run_gpu_stage1", 'advance=not failures', 'advance=True'),
    ("parity", "telemetry", "b <= a", "b < a"),
]


def execute(path, sections):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WEIGHTS="0")
    flags = ["-I", "-B"] + (["-O"] if sys.flags.optimize else [])
    if sys.warnoptions:
        flags += ["-W", "error"]
    return subprocess.run([sys.executable, *flags, str(path / "verify_stage1_harness.py"), *sections],
                          env=env, capture_output=True, cwd=path, timeout=60)


def run():
    errors = []
    sections = sorted({m[0] for m in MUTANTS})
    control = execute(ROOT, sections)
    if control.returncode or control.stderr or not control.stdout.startswith(b"PASS "):
        raise RuntimeError("unmutated control failed")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for f in ROOT.glob("*.py"):
            shutil.copyfile(f, path/f.name)
        shutil.copytree(ROOT/"fixtures", path/"fixtures")
        for i, (section, module, old, new) in enumerate(MUTANTS, 1):
            filename = path/(module+".py")
            base = filename.read_text()
            if base.count(old) != 1 or old == new:
                raise ValueError(f"bad mutation site {i}")
            mutant = base.replace(old, new)
            compile(mutant, module, "exec")
            filename.write_text(mutant)
            test = execute(path, [section])
            filename.write_text(base)
            if test.returncode != 7 or test.stderr or not test.stdout.startswith(f"REJECT {section} ".encode()):
                errors.append((i, test.returncode, test.stdout, test.stderr[-300:]))
    if errors:
        raise RuntimeError(str(errors))
    print(f"PASS {len(MUTANTS)}/{len(MUTANTS)} killed, 0 survivors, 0 crashes")


if __name__ == "__main__":
    run()
