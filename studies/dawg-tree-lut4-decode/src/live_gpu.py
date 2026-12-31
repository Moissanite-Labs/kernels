"""Run the sealed --gpu entry with stricter admission, step logging and a sixth arm.

No files in the release or the preregistration are edited. Log points are
inserted into hash-checked Python sources in memory. All variants use the
same v4 Session, timer, prefix snapshot, sampler, cache digest and guard.
"""
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import textwrap
import time

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import run_gpu_bench as b

require = b.require
BASE = b.HERE
sealed_execute = b.execute
REQUIRED = {"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def instrument(fn, inserts, **extras):
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in inserts:
        require(src.count(old) == 1, f"unexpected source at {old}")
        src = src.replace(old, new)
    ns = dict(fn.__globals__, **extras)
    exec(compile(src, f"<logged {fn.__qualname__}>", "exec"), ns)
    return ns[fn.__name__]


def log_steps(decode, tree):
    # Timestamp after each committed group. End includes final stream drain.
    decode.Session.generate = instrument(decode.Session.generate, [
        ("start = time.monotonic()", "log = []\n    start = time.monotonic()"),
        ("history.extend(predictions[:n])", """history.extend(predictions[:n])
        log.append((time.monotonic(), predictions[:n], p, predictions))"""),
        ('"ids": ids,', '"ids": ids, "trace": log, "steps": len(log),')])
    tree.generate_tree = instrument(tree.generate_tree, [
        ("start = time.monotonic()", "log = []\n    start = time.monotonic()"),
        ("if ids[-1] in EOS:", """log.append((time.monotonic(), emitted, None if tree is None or len(tree)==1 else
                    (tree.tokens, tree.parent, commit.accepted_node_indices), preds if tree is not None and len(tree)>1 else emitted))
        if ids[-1] in EOS:"""),
        ("ids=ids,", "ids=ids, trace=log,")])


def extended(tasks, out, uid, torch):
    import tree_runtime as tree
    from v4_turbo import decode
    log_steps(decode, tree)
    out.joinpath("extension.json").write_text(json.dumps(dict(
        mode=os.environ["STAGE"], source=b.sha(HERE), env=REQUIRED,
        trace=["monotonic_s", "emitted", "proposal_or_tree", "target_predictions"],
        rotation="preregistered five first then supplemental pld4"), indent=2))
    cap = decode.Session.capture
    timings = []
    def capture(self, fn):
        t = time.monotonic()
        g = cap(self, fn)
        timings.append([fn.__name__, t, time.monotonic()])
        return g
    decode.Session.capture = capture
    def action(arm, s, native, runtime, lib, tree_runtime):
        decode.WIDTH = 4 if arm == "pld4" else 8
        decode.Session.generate.__globals__["WIDTH"] = decode.WIDTH
        run = b.action("pld8" if arm == "pld4" else arm, s, native, runtime, lib, tree_runtime)
        def timed():
            row = run()
            row['capture_warmup'] = timings.copy()
            timings.clear()
            row['peak_allocated'] = torch.cuda.max_memory_allocated()
            return row
        return timed
    run_all = instrument(sealed_execute, [
        ('if arm == "pld8":', 'if arm in ("pld4", "pld8"):'),
        ('rows[arm] = row', '''rows[arm] = row
            dest.write_text(json.dumps(record))
            if "base" in rows:
                compare(rows)''')], action=action)
    return run_all([(n, r, ids, order + ["pld4"]) for n, r, ids, order in tasks], out, uid, torch)


def main():
    require(all(os.environ.get(k) == v for k, v in REQUIRED.items()), "launch environment")
    if sys.argv[1:] == ["--gpu"]:
        # Use the unmodified --gpu CLI including its validation. Supply guard
        # options at its exec boundary to avoid deadlocking on two heavy locks.
        exe = os.execv
        def admit(path, argv):
            require(argv == [*b.PY, str(b.GUARD), "--require-gpu-idle", "--pool", "heavy",
                             "--exec", "--", *b.PY, str(BASE), "--supervise"], "unknown launch")
            args = [*b.PY, str(b.GUARD), "--exec", "--min-mem-gib", "10", "--require-gpu-idle",
                    "--timeout-seconds", "3000", "--json", "--pool", "heavy", "--",
                    *b.PY, str(HERE), "--supervise"]
            print(json.dumps(dict(entry=sys.argv, guard=args, env=REQUIRED)), flush=True)
            exe(path, args)
        os.execv = admit
        runpy.run_path(str(BASE), run_name="__main__")
        raise RuntimeError("expected exec")
    require(os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") == "1", "guard required")
    if sys.argv[1:] == ["--supervise"]:
        require(int(b.smi("--query-gpu=memory.used")) < 300, "GPU busy")
        b.HERE = HERE
        try:
            b.supervisor()
        finally:
            require(int(b.smi("--query-gpu=memory.used")) < 50, "absolute memory gate")
    elif sys.argv[1] == "--worker":
        out = Path(sys.argv[2])
        b.execute = extended
        orig = b.summary
        def all_six(records):
            b.ARMS = [*b.ARMS, "pld4"]
            try:
                return orig(records)
            finally:
                b.ARMS = b.ARMS[:-1]
        b.summary = all_six
        b.worker(out, sys.argv[3])
    else:
        raise RuntimeError("use --gpu")


if __name__ == "__main__":
    main()
