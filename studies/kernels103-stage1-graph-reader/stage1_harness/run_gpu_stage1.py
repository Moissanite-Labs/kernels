"""No accelerator discovery on the CPU path. GPU mode requires explicit opt-in."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arms_spec import ARMS, BLOCK, D, LENGTHS, PRIMARY, SEEDS, STEPS, budget
from benchmark_gen import Output, evaluation, frozen, generated, manifest
from causal_span_tokenizer import MODES, profile
from diagnostic_replay import cells, gates, historical, replay
from graph_ledger import Event
from telemetry import Board, Meter


def encode(row):
    return json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def workloads(seed, smoke):
    if smoke:
        yield generated(seed, LENGTHS[0], 3, "cross_update")
        yield next(frozen(seed))[0]
    else:
        yield from evaluation(seed)


def score(case, out, common, stats, arm):
    if arm == "B":
        h = len(case.chain)
        good = out.answer == case.target
        return Counter(queries=1, correct=int(good), **{f"hop{h}_ok": int(good), f"hop{h}_n": 1})
    if arm == "0":
        common[case.key] = tuple((e.op, e.confidence) for e in out.events)
    # Keep the proposer, query and its own realised trajectory. Only change the
    # write policy on the frozen tape. This is not an online feedback rerun.
    fixed = Output(tuple(Event(op, *e.triple, priority)
                         for (op, priority), e in zip(common[case.key], out.events, strict=True)), out.query)
    stats.setdefault("arm0_locked_binding", Counter()).update(replay(case, fixed)[1])
    for key, tag, (answer, m) in cells(case, out):
        stats.setdefault(key, {"tag": tag, "counts": Counter()})["counts"].update(m)
        if key == "actual_locked":
            if answer != out.answer:
                raise ValueError("online and replay answers differ")
            actual = m
    return actual


def receipt(arm, seed, net, device, smoke, board, system, common, fp):
    import torch
    from reader import predict
    sync = torch.cuda.synchronize if board else lambda: None
    split = {}
    warm = generated(seed, LENGTHS[0], 0, "clean", "train")
    predict(net, warm.text, Counter(), sync)
    for case in workloads(seed, smoke):
        unit = f"{case.bank}/{case.tokens}"
        stats = split.setdefault(unit, {"metrics": Counter(), "runtime": Counter(), "branches": {}})
        t = Counter()
        if board:
            torch.cuda.reset_peak_memory_stats(device)
        sync()
        with Meter(board, system) as meter:
            out = predict(net, case.text, t, sync)
        peak = torch.cuda.max_memory_allocated(device) if board else None
        t["prefill_ns"] = t["encoder_ns"]+t["head_ledger_ns"]
        m = score(case, out, common, stats, arm)
        stats["metrics"].update(m)
        stats["branches"].setdefault(case.branch, Counter()).update(m)
        rt = stats["runtime"]
        rt.update(t)
        rt["wall_ns"] += meter.ns
        rt["bytes"] += len(case.text)
        rt["native_tokens"] += case.tokens
        rt["clauses"] += len(case.labels)+1
        if board:
            rt["peak_bytes"] = max(peak, rt["peak_bytes"])
            rt["twice_pj"] += meter.area
            rt["samples"] += len(meter.trace)
        if system:
            rt["system_uj"] += meter.uj
        if fp:
            fp.write(encode(dict(arm=arm, seed=seed, key=case.key, input_sha256=hashlib.sha256(case.text).hexdigest(),
                                 output=out, metrics=m, ns=t, power_ns_mw=meter.trace,
                                 peak_bytes=peak, **meter.metrics(len(case.text), m["correct"])))+"\n")
    for stats in split.values():
        rt, m = stats["runtime"], stats["metrics"]
        peak = rt["peak_bytes"]/2**20 if board else None
        joules = rt["twice_pj"]/2e12 if board else None
        system_j = rt["system_uj"]/1e6 if system else None
        stats["serving"] = dict(peak_vram_mib=peak,
                                nvml_avg_power_w=joules*1e9/rt["wall_ns"] if board else None,
                                board_j=joules, system_j=system_j,
                                energy_j_per_correct=joules/m["correct"] if board and m["correct"] else None,
                                system_j_per_correct=system_j/m["correct"] if system and m["correct"] else None,
                                parser_us_per_tok=rt["parser_ns"]/1000/rt["bytes"],
                                **{"tok/s": rt["bytes"]*10**9/rt["wall_ns"]})
        if not board and any(stats["serving"][k] is not None for k in
                             ("peak_vram_mib", "energy_j_per_correct", "nvml_avg_power_w", "system_j")):
            raise ValueError("CPU telemetry fabricated")
    return split


def measure(arm, seed, args, board, common, fp):
    import torch
    from reader import Reader
    from training import train
    d, steps = (16, 2) if args.smoke_cpu else (D, STEPS)
    device = "cuda:0" if board else "cpu"
    torch.random.default_generator.manual_seed(seed)
    if board:
        torch.cuda.manual_seed(seed)
    net = Reader(arm, d).to(device)
    before = next(net.parameters()).detach().clone()
    train(net, seed, steps)
    if torch.equal(before, next(net.parameters())):
        raise ArithmeticError("no optimiser update")
    del before
    return receipt(arm, seed, net, device, args.smoke_cpu, board, args.system_uj, common, fp)


def verdict(results):
    """Per-seed and per-bank gates. Missing evidence cannot qualify."""
    report = {}
    for name in ("1", "2", "3a", "3b"):
        failures = []
        for seed in SEEDS:
            row = results[str(seed)]
            for unit in ["102/16384"] + [f"ood/{n}" for n in LENGTHS]:
                x, y = row[name][unit], row["0"][unit]
                a, b = x["metrics"], y["metrics"]
                t, u = x["runtime"], y["runtime"]
                if a["queries"] != (120 if unit.startswith("102") else 72) or a["queries"] != b["queries"]:
                    raise ValueError("incomplete pairing")
                criteria = {
                    "actual": a["correct"] > b["correct"] and a["chain_correct"] > b["chain_correct"],
                    "policy": gates(a, unit.startswith("ood")),
                    "latency": 100*t["wall_ns"] <= 110*u["wall_ns"],
                    "allocation": 0 < t["peak_bytes"] <= 1024**3,
                    "board_efficiency": min(t["twice_pj"], u["twice_pj"], b["correct"]) > 0 and t["twice_pj"]*b["correct"] <= u["twice_pj"]*a["correct"],
                    "system_efficiency": min(t["system_uj"], u["system_uj"], b["correct"]) > 0 and t["system_uj"]*b["correct"] <= u["system_uj"]*a["correct"],
                }
                if name == "3b" and unit.startswith("ood"):
                    criteria["feedback"] = a["cross_ok"] > row["3a"][unit]["metrics"]["cross_ok"]
                failures.extend(f"{seed}/{unit}/{k}" for k, v in criteria.items() if not v)
        report[name] = dict(advance=not failures, failures=failures)
    return report


def run(args, board):
    import torch
    if not board:
        torch.set_num_threads(1)
        from neural_checks import check_modules
        check_modules()
    results = {}
    seeds = SEEDS if board else SEEDS[:1]
    arms = PRIMARY + ("pool",)
    for seed in seeds:
        common = {}
        row = results[str(seed)] = {}
        for name in arms:
            if board:
                print(f"seed={seed} arm={name}", flush=True)
                path = args.out / f"{seed}-{name}.jsonl.gz"
                with gzip.open(path, "xt", encoding="ascii") as fp:
                    row[name] = measure(name, seed, args, board, common, fp)
                (args.out / f"{seed}-{name}.json").write_text(encode(row[name])+"\n")
            else:
                row[name] = measure(name, seed, args, board, common, None)
            gc.collect()
            if board:
                cleanup(torch)
    if not board:
        if any(set(r) != {"102/16384", "ood/4096"} for r in row.values()):
            raise ValueError("smoke coverage")
        print(encode(dict(arms=list(arms), banks=["102", "ood"], finite=True,
                          train_steps=2, nvml="stub", weights=0, device="cpu")))
    else:
        return dict(results=results, gates=verdict(results))


def cleanup(torch):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    remaining = torch.cuda.memory_allocated()
    if remaining != 0 or torch.cuda.memory_reserved() != 0:
        raise RuntimeError(f"nonzero allocator after teardown {remaining}")
    return remaining


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke-cpu", action="store_true")
    group.add_argument("--gpu", action="store_true", help="only after exclusive GPU release")
    p.add_argument("--out", type=Path, help="new run directory for GPU mode")
    p.add_argument("--system-uj", type=Path, help="optional external whole-machine cumulative microjoule file")
    args = p.parse_args()
    if os.environ.get("WEIGHTS", "0") != "0":
        p.error("WEIGHTS=0 required")
    if args.smoke_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if args.system_uj or args.out:
            p.error("smoke runs are ephemeral")
        run(args, None)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or not args.out:
        p.error("GPU mode needs explicit CUDA_VISIBLE_DEVICES=0 and --out")
    args.out.mkdir(parents=True, exist_ok=False)
    splits = manifest()
    if splits != json.loads((HERE / "fixtures/splits.json").read_bytes()):
        raise ValueError("training or evaluation mismatch")
    hist = historical()
    if hist != json.loads((HERE / "fixtures/replay102.json").read_bytes()):
        raise ValueError("historical replay mismatch")
    import torch
    config = dict(utc=datetime.now(timezone.utc).isoformat(), torch=torch.__version__, seeds=SEEDS, splits=splits,
                  arms={name: budget(name) for name in ARMS}, d=D, steps=STEPS, block=BLOCK,
                  system_uj=str(args.system_uj) if args.system_uj else None, replay=fingerprint(hist),
                  parser=[profile(next(frozen(SEEDS[0]))[0].text, mode) for mode in MODES],
                  source={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob("*.py")})
    (args.out / "config.json").write_text(encode(config)+"\n")
    board = Board()
    try:
        result = run(args, board)
    finally:
        try:
            clean = cleanup(torch)
            (args.out / "teardown.json").write_text(encode(dict(allocated_bytes=clean, reserved_bytes=0))+"\n")
        finally:
            board.close()
    (args.out / "results.json").write_text(encode(result)+"\n")
    print(encode(dict(cleanup_bytes=clean, gates=result["gates"])))


if __name__ == "__main__":
    main()
