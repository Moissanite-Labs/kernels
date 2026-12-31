"""Default = CPU-only plan. Explicit --gpu runs a guarded subprocess."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
if __name__ == "__main__":
    from importlib.util import find_spec

    if find_spec("tokenizers") is None:
        env_python = Path.home() / ".venvs/aletheia-gpu/bin/python"
        if Path(sys.prefix) == env_python.parent.parent:
            raise RuntimeError("Install the release requirements")
        os.execv(str(env_python), [str(env_python), "-I", "-B", *sys.argv])
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from workloads import ROOT, RELEASE, LIMIT, POLICY, EOS, cases, sha

PLAN = ROOT / "PREREGISTRATION_GPU.json"
GUARD = Path.home() / "Projects/expedition/scripts/host_resource_guard.py"
PY = [sys.executable, "-I", "-B"]
ARMS = ["base", "pld8", "tree8", "tree12", "tree16"]


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def schedule():
    for i, (name, regime, ids) in enumerate(cases()):
        j = i % len(ARMS)
        yield name, regime, ids, ARMS[j:] + ARMS[:j]


def validate():
    spec = json.loads(PLAN.read_text())
    require(
        (LIMIT, POLICY, ARMS, list(EOS))
        == (spec["budget"], spec["tree"], spec["arms"], spec["eos"]),
        "policy drift",
    )
    require(
        spec["nvml_period_ms"] == 5 and spec["cold_latency_ratio_lt"] == 1.01,
        "gate drift",
    )
    for place, files in ((ROOT, spec["files"]), (RELEASE, spec["release"])):
        for key, digest in files.items():
            require(sha(place / key) == digest, "changed " + key)
    require(sha(GUARD) == spec["guard_sha256"], "host guard changed")
    tasks = list(schedule())
    require(
        [t[0] for t in tasks] == spec["tasks"] and len(tasks) == 24, "tasks changed"
    )
    require(
        all(
            len(t[2]) + LIMIT <= 262144 and sorted(t[3]) == sorted(ARMS) for t in tasks
        ),
        "invalid plan",
    )
    return tasks


def smi(query):
    return subprocess.check_output(
        ["nvidia-smi", "--id=0", query, "--format=csv,noheader,nounits"], text=True
    ).strip()


def supervisor():
    require(
        os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") == "1",
        "missing resource guard",
    )
    uid = smi("--query-gpu=uuid")
    before = int(smi("--query-gpu=memory.used"))
    out = ROOT / "gpu_runs" / str(time.time_ns())
    out.mkdir(parents=True)
    (out / "plan.json").write_bytes(PLAN.read_bytes())
    print("Run directory", out, flush=True)
    try:
        subprocess.run([*PY, str(HERE), "--worker", str(out), uid], check=True)
    finally:
        # Only the exited worker held a CUDA context. Include other desktop
        # allocations in the absolute reading and check the delta separately.
        for _ in range(100):
            after = int(smi("--query-gpu=memory.used"))
            pids = smi("--query-compute-apps=pid")
            if not pids and after - before < 50:
                break
            time.sleep(0.1)
        receipt = dict(
            uuid=uid,
            baseline_mib=before,
            after_mib=after,
            delta_mib=after - before,
            compute_pids=pids,
            pass_teardown=not pids and after - before < 50,
        )
        (out / "teardown.json").write_text(json.dumps(receipt, indent=2))
        require(receipt["pass_teardown"], "residual GPU use")


def polling(telemetry, uid):
    class Board5ms(telemetry.Sampler):
        def __init__(self):
            self.samples = []
            self.failure = None
            self.source = "NVML board only"
            self.child = subprocess.Popen(
                [*PY, str(HERE), "--poll", uid],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            self.thread = threading.Thread(target=self.collect, daemon=True)

    return Board5ms()


def action(arm, s, native, runtime, lib, tree_runtime):
    if arm == "base":
        return lambda: s.generate("turbo")
    if arm == "pld8":
        s.capture_verifier()
        return lambda: s.generate("suffix-pld")
    graphs = tree_runtime.capture_tree(s, int(arm[4:]), native, runtime, lib)
    return lambda: tree_runtime.generate_tree(s, graphs)


def compare(rows):
    ref = rows["base"]
    for name, row in rows.items():
        a, b = ref["ids"], row["ids"]
        row["mismatches"] = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
        row["compared"] = max(len(a), len(b))
        row["cache_parity"] = ref["cache_sha256"] == row["cache_sha256"]
        row["speedup"] = row["tok_s"] / ref["tok_s"]
        row["latency_ratio"] = 1 / row["speedup"]
        require(
            row["mismatches"] == 0 and row["cache_parity"],
            f"{name} token or cache parity failed",
        )


def summary(records):
    require(len(records) == 24, "incomplete suite")
    report = {}
    for regime in ["code", "rag", "structured", "cold", "all"]:
        group = [r["runs"] for r in records if regime == "all" or regime == r["regime"]]
        require(len(group) == (24 if regime == "all" else 6), "bad grouping")
        stats = {}
        for arm in ARMS:
            rows = [r[arm] for r in group]
            n = sum(r["tokens"] for r in rows)
            seconds = sum(r["end"] - r["start"] for r in rows)
            total_j = sum(r["energy"]["energy_wh_run"] * 3600 for r in rows)
            stats[arm] = dict(
                tokens=n,
                seconds=seconds,
                tok_s=n / seconds,
                tok_j=n / total_j,
                mismatches=sum(r["mismatches"] for r in rows),
                speedup=1 if arm == "base" else stats["base"]["seconds"] / seconds,
            )
            if regime == "cold" and arm.startswith("tree"):
                stats[arm]["cold_pass"] = seconds / stats["base"]["seconds"] < 1.01
        report[regime] = stats
    return report


def kernel_probe(model, runtime, tree_runtime, lib, torch):
    # Probe both formats, every launch width and every packed matrix shape.
    torch.manual_seed(71)
    found = set()
    for layer in model.modules():
        if type(layer) is not runtime.PackedLinear:
            continue
        key = (layer.signs is None, layer.in_features, layer.out_features)
        if key in found:
            continue
        found.add(key)
        x = torch.randn((1, 16, layer.in_features), device="cuda", dtype=torch.bfloat16)
        ref = torch.cat([layer(t) for t in x.split(1, dim=1)], dim=1)
        for width in (1, 2, 4, 8, 12, 16):
            y = tree_runtime.project(lib, layer, x[:, :width])
            require(
                torch.equal(y.view(torch.uint8), ref[:, :width].view(torch.uint8)),
                f"kernel mismatch {key} {width}",
            )
    return sorted(found)


def prefill_layout(model, runtime, native):
    # Undo the release's byte permutation for the next prompt. No second
    # checkpoint copy is kept resident. Restore the real conditioning method.
    for layer in model.modules():
        if type(layer) is runtime.PackedLinear and layer.signs is not None:
            layer.data = (
                layer.data.permute(0, 4, 1, 3, 2)
                .contiguous()
                .view(layer.out_features, -1)
            )
    del model.model.loop_conditions
    model.model._precomputed_active = False
    native.prepare(model, runtime)


def execute(tasks, out, uid, torch):
    import tree_runtime
    from v4_turbo import native, decode, telemetry

    telemetry.TARGET_HZ = 200
    telemetry.MIN_HZ = 160
    lib = tree_runtime.kernels()
    runtime = decode.load_runtime(RELEASE)
    native.library()
    model = runtime.load_packed(RELEASE, "cuda")
    native.prepare(model, runtime)
    records = []
    for name, regime, ids, order in tasks:
        s = decode.Session(model, ids, LIMIT)
        require(
            [len(getattr(s.cache, k)) for k in decode.STORES] == [56, 56, 15, 15],
            "unexpected cache layout",
        )
        native.install(model, runtime)
        if not records:
            shapes = kernel_probe(model, runtime, tree_runtime, lib, torch)
            (out / "kernel_parity.json").write_text(
                json.dumps(
                    dict(shapes=shapes, widths=[1, 2, 4, 8, 12, 16], byte_diff=0)
                )
            )
        s.full = s.capture(s.scalar)
        rows = {}
        record = dict(
            name=name, regime=regime, prompt_tokens=len(ids), order=order, runs=rows
        )
        dest = out / (name + ".json")
        for arm in order:
            torch.cuda.reset_peak_memory_stats()
            run = action(arm, s, native, runtime, lib, tree_runtime)
            with polling(telemetry, uid) as sampler:
                row = run()
                sampler.through(row["end"])
            row["energy"] = telemetry.energy(
                sampler.samples, row["start"], row["end"], row["tokens"], sampler.source
            )
            row["nvml"] = [p._asdict() for p in sampler.samples]
            row["cache_sha256"] = decode.fingerprint(s.cache)
            row["peak_reserved"] = torch.cuda.max_memory_reserved()
            rows[arm] = row
            dest.write_text(json.dumps(record))
            print(name, arm, row["tokens"], row["tok_s"], flush=True)
            del run
            if arm == "pld8":
                for attr in (
                    "restore",
                    "block",
                    "history",
                    "inputs",
                    "verified",
                    "count",
                ):
                    delattr(s, attr)
            gc.collect()
            torch.cuda.empty_cache()
        try:
            compare(rows)
        finally:
            dest.write_text(json.dumps(record))
        records.append(record)
        del s
        prefill_layout(model, runtime, native)
        gc.collect()
        torch.cuda.empty_cache()
    return summary(records)


def worker(out, uid):
    require(os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") == "1", "missing guard")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "select GPU 0")
    tasks = validate()
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
    os.environ["CUDA_ARCH"] = "86"
    os.environ["CUDA_VISIBLE_DEVICES"] = uid
    import torch

    props = torch.cuda.get_device_properties(0)
    require(
        "3080" in props.name
        and (props.major, props.minor) == (8, 6)
        and 7.5 < props.total_memory / 2**30 < 8.5,
        "wrong GPU",
    )
    sys.path.insert(0, str(RELEASE))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        results = execute(tasks, out, uid, torch)
    stream.synchronize()
    gc.collect()
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear:
        clear()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    results["allocated_after"] = torch.cuda.memory_allocated()
    results["reserved_after"] = torch.cuda.memory_reserved()
    results["gpu"] = props.name
    results["plan_sha256"] = sha(PLAN)
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["all"]), flush=True)
    require(
        results["allocated_after"] == 0 and results["reserved_after"] < 50 * 2**20,
        "live allocation after teardown",
    )
    require(
        all(results["cold"][a]["cold_pass"] for a in ARMS[2:]),
        "cold regression gate failed",
    )


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--gpu", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    group.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    group.add_argument("--poll", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.gpu:
        require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
            "phase 2 requires explicit GPU 0",
        )
        validate()
        os.execv(
            sys.executable,
            [
                *PY,
                str(GUARD),
                "--require-gpu-idle",
                "--pool",
                "heavy",
                "--exec",
                "--",
                *PY,
                str(HERE),
                "--supervise",
            ],
        )
    elif args.supervise:
        supervisor()
    elif args.worker:
        worker(Path(args.worker[0]), args.worker[1])
    elif args.poll:
        require(
            os.environ.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") == "1", "missing guard"
        )
        sys.path.insert(0, str(RELEASE))
        from v4_turbo import telemetry

        telemetry.TARGET_HZ = 200
        telemetry.poll_board(args.poll)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        tasks = validate()
        require(
            "torch" not in sys.modules and "v4_turbo.telemetry" not in sys.modules,
            "GPU imports",
        )
        print(
            json.dumps(
                dict(
                    dry_run=True,
                    tasks=len(tasks),
                    arms=ARMS,
                    runs=sum(len(t[3]) for t in tasks),
                    prompt_tokens=sum(len(t[2]) for t in tasks),
                    plan_sha256=sha(PLAN),
                )
            )
        )


if __name__ == "__main__":
    main()
