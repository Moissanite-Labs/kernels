"""Single-site mutants. Require an explicit failed semantic check, never a crash."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SIM = "discourse_register_sim.py"
VERIFY = "verify_theory.py"

# identifier, check group, unique original snippet, replacement
READER = (
    ("peek-at-suffix", "causal", "for byte in source:", "for byte in tuple(source):"),
    (
        "emit-partial",
        "causal",
        "self.buf.append(byte)",
        "self.buf.append(byte)\n                return Result(ABSTAIN)",
    ),
    (
        "commit-before-delimiter",
        "causal",
        "self.buf.append(byte)",
        "self.buf.append(byte)\n                self.d.ordinal = ONE",
    ),
    ("grow-buffer", "causal", "len(self.buf) < WINDOW - 1", "True"),
    ("window-off-one", "causal", "len(self.buf) < WINDOW - 1", "len(self.buf) < WINDOW"),
    ("miss-overflow", "causal", "return self.d.block()", "return Result(ABSTAIN)"),
    ("delete-by-key", "discourse", "if old != edge[2]:", "if False:"),
    ("delete-new-object", "streaming", "if old != edge[2]:", "if old == edge[2]:"),
    ("missing-is-success", "discourse", '"MISSING"', '"DELETED"'),
    (
        "deny-deletes",
        "discourse",
        "return Result(REJECT, m.group(2, 3, 1))",
        "return self.commit(RETRACT, m.group(2, 3, 1))",
    ),
    ("first-mentor", "discourse", "self.ordinal = ONE", "self.ordinal = i if i is not None else DEAD"),
    ("last-mentor", "discourse", "elif self.ordinal == ONE:", "elif self.ordinal != DEAD:"),
    ("no-invalidation", "discourse", "self.d.invalidate(killed)", "self.d.invalidate(None)"),
    ("bypass-role", "discourse", "if m and focus and d.topic:", "if m and focus:"),
    ("wrong-role", "discourse", "m[2], focus[2]", "m[2], focus[0]"),
    ("pronoun-as-name", "discourse", "She|He|They", "He|They"),
    ("copy-fixed-name", "discourse", "m[2], focus[2]", 'm[2], "Maya"'),
    (
        "ignore-frame",
        "discourse",
        "if d.frame != REAL:\n            return Result(ABSTAIN)\n        if neutral",
        "if False:\n            return Result(ABSTAIN)\n        if neutral",
    ),
    ("reset-inside-quote", "discourse", "if d.frame == REAL and not question", "if not question"),
    (
        "nested-leak",
        "discourse",
        "if d.frame != REAL:\n                return d.block()",
        "if d.frame != REAL:\n                return Result(ABSTAIN)",
    ),
    ("rumor-ignored", "discourse", "That was only a rumor", "Old rumor"),
    ("code-collision", "minimal", "2 * self.focus + int(self.topic)", "2 * self.focus"),
    ("capacity", "discourse", "SLOTS = 32", "SLOTS = 33"),
)
THEORY = (
    ("current-threshold", "geometry", "alpha=F(1, 10)", "alpha=F(1, 5)"),
    ("addition-threshold", "geometry", "add=F(1, 50)", "add=F(1, 25)"),
    ("deletion-threshold", "geometry", "delete=F(1, 50)", "delete=F(1, 25)"),
    ("edit-threshold", "geometry", "gamma=F(3, 20)", "gamma=F(1, 4)"),
    ("collapse-match-bit", "geometry", "(p.cell, p.h, p.m) if refine", "(p.cell, p.h) if refine"),
    ("use-gold-label", "geometry", "else (p.cell,)", "else (p.cell, p.kind)"),
    ("ignore-guard", "geometry", "p.m if guard else p.h", "p.h"),
    ("delete-vote-is-effect", "geometry", "p.m if guard else p.h", "p.m if guard else 1"),
    ("raw-masking", "geometry", "lambda p: 1, lambda p: p.h", "lambda p: p.h, lambda p: p.h"),
    ("condition-survivors", "geometry", "den[j] += p.weight", "den[j] += p.weight * p.valid"),
    ("alter-support", "geometry", "max(dot(lam, a) for a in u)", "min(dot(lam, a) for a in u)"),
    ("skip-interior-splits", "geometry", "candidates.add(u)", "candidates.add(total)"),
    ("gate-equality", "panel", "10 * c >= 9 * 3 * n", "10 * c > 9 * 3 * n"),
    ("raw-cap", "panel", "20 * raw <= 3 * n", "20 * raw <= 4 * n"),
    ("wrong-exposure", "panel", "50 * fd <= 13 * n", "50 * fd <= 14 * n"),
    ("skip-stale", "panel", "20 * revoke_stale >= 17 * n", "True"),
    ("reverse-direction", "panel", "int(d < direction)", "int(d > direction)"),
    ("readout-skip", "window", "signature.append(aux)", "signature.append(window[0])"),
    ("missing-credit", "score", "(not delete or correct_edit)", "True"),
    ("broken-chain-credit", "score", "ok and prefix and g.get", "ok and g.get"),
    ("wrong-query-credit", "score", "q.query == c.query and q.answer", "q.answer"),
    ("stale-credit", "score", "and last.old == old", "and True"),
)


def main():
    flags = ["-I", "-B"]
    if sys.flags.optimize:
        flags.insert(1, "-O")
    if "error" in sys.warnoptions:
        flags.extend(["-W", "error"])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    failed = {}
    baselines = set()
    files = {n: ROOT.joinpath(n).read_text() for n in (SIM, VERIFY)}
    with TemporaryDirectory() as temp:
        d = Path(temp)
        for n, text in files.items():
            d.joinpath(n).write_text(text)

        def run(check):
            return subprocess.run(
                [sys.executable, *flags, VERIFY, "--check", check],
                cwd=d,
                capture_output=True,
                check=False,
                env=env,
                timeout=120,
            )

        for name, mutants in ((SIM, READER), (VERIFY, THEORY)):
            original = files[name]
            for tag, group, old, new in mutants:
                if group not in baselines:
                    base = run(group)
                    if base.returncode or base.stderr or not base.stdout.startswith(b"PASS "):
                        raise RuntimeError(("baseline", group, base.stdout, base.stderr))
                    baselines.add(group)
                if tag in failed or old == new or original.count(old) != 1:
                    raise ValueError(("invalid mutation", tag, original.count(old)))
                mutant = original.replace(old, new)
                compile(mutant, name, "exec")
                d.joinpath(name).write_text(mutant)
                result = run(group)
                d.joinpath(name).write_text(original)
                if (
                    result.returncode != 3
                    or result.stderr
                    or not result.stdout.startswith(b"CHECK FAILED ")
                ):
                    raise RuntimeError((tag, result.returncode, result.stdout, result.stderr))
                failed[tag] = result.stdout.decode("ascii").strip().removeprefix("CHECK FAILED ")
    n = len(READER) + len(THEORY)
    if len(failed) != n:
        raise ValueError("coverage")
    print(
        "PASS "
        + json.dumps(
            {"total": n, "killed": len(failed), "reasons": failed}, sort_keys=True, separators=(",", ":")
        )
    )


if __name__ == "__main__":
    main()
