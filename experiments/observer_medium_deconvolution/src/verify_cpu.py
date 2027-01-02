"""Derive decisions and pairs from point scores, timings and board samples."""
from bisect import bisect_left, bisect_right
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decisions import decide

ROOT = HERE.parent / "results"
STAGES = ("lens", "pilot", "11", "22", "33")
ARMS = {
    "lens": "raw gain rank8 orth scramble dark shuffle",
    "pilot": "raw dark neutral shuffle pilot orth scramble iso",
    "depth": "A B C margin small iso perm scramble innovation",
}
NOTICE = ("Uncontrolled laptop. GPU board only, excluding CPU and RAM. "
          "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
          "(thermal state, ambient temperature, fan curve, and dynamic power limits).")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(x, y):
    check(math.isfinite(x) and math.isclose(x, y, rel_tol=2e-12, abs_tol=1e-13), (x, y))


def audit_trace(base, meta, runs):
    with gzip.open(base.with_suffix(".csv.gz"), "rt") as stream:
        samples = list(csv.DictReader(stream))
    times = [float(v["t"]) for v in samples]
    power = [float(v["power"]) for v in samples]
    check(all(a < b for a, b in zip(times, times[1:])), "sample order")
    check(all(math.isfinite(p) and p >= 0 for p in power), "board power")
    check(all(0 <= int(v["utilization"]) <= 100 and 0 < float(v["temp"]) < 150
              and 0 <= float(v["memory_mib"]) <= 8192 for v in samples), "board samples")
    peak = max(float(v["memory_mib"]) for v in samples)
    same(peak, meta["nvml_peak_mib"])
    mib, util = (int(base.with_suffix(ext).read_text()) for ext in (".mib", ".util"))
    check(meta["success"] and meta["cleanup_bytes"] == 0 and 0 <= mib < 50 and util == 0,
          "teardown")
    check(0 < peak <= 5939 and meta["capability"] == [8, 6] and meta["total_memory"] <= 8*2**30,
          "board gate")
    rates, gaps = [], []
    previous = meta["start"]
    for row in [*meta["warmups"], *runs, meta]:
        a, b = row["start"], row["end"]
        if row is not meta:
            check(previous <= a < b <= meta["end"], "timing overlap")
            previous = b
            same(row["tps"], row["tokens"] / (b-a))
        check(times[0] <= a < b <= times[-1], "brackets")
        lo, hi = bisect_left(times, a), bisect_right(times, b)
        check(hi-lo == row["sample_count"] and hi-lo >= 2, "sample count")
        hz = (hi-lo-1)/(times[hi-1]-times[lo])
        gap = max(times[j+1]-times[j] for j in range(lo, hi-1))
        same(hz, row["measured_hz"])
        same(gap, row["max_sample_gap_s"])
        check(row["source"] == ("pynvml-stage" if row is meta else "pynvml"), "sensor")
        check(max(float(s["temp"]) for s in samples[lo:hi]) == row["gpu_temp_c"], "temperature")
        check(row["target_hz"] == 100 and row["disclaimer"] == NOTICE, "telemetry fields")
        rates.append(hz)
        gaps.append(gap)
        joules = 0.
        for i in range(max(0, lo-1), min(hi, len(times)-1)):
            start, stop = max(times[i], a), min(times[i+1], b)
            slope = (power[i+1]-power[i])/(times[i+1]-times[i])
            watts = power[i]+slope*((start+stop)/2-times[i])
            joules += (stop-start)*watts
        same(joules/3600, row["energy_wh_run"])
        same(row["tokens"]/joules, row["energy_tok_per_j"])
        same(joules/row["tokens"], row["energy_j_per_tok"])
        same(joules/(b-a), row["nvml_avg_power_w"])
    def stats(items):
        if not items:
            return None
        freq = [x["measured_hz"] for x in items]
        worst = max(x["max_sample_gap_s"] for x in items)
        return dict(hz=[min(freq), max(freq)], max_gap_ms=worst*1000,
                    valid=min(freq) >= 90 and max(freq) <= 110 and worst <= .05)

    gaps_over_limit = [[t-meta["start"], (u-t)*1000] for t,u in zip(times, times[1:])
                       if meta["start"] <= t < u <= meta["end"] and u-t > .05]
    return dict(deployment=stats(runs), warmup=stats(meta["warmups"]), stage=stats([meta]),
                gaps_over_limit=gaps_over_limit, peak_mib=peak, live_bytes=meta["cleanup_bytes"], post_mib=mib, post_util=util,
                runs=len(runs), warmups=len(meta["warmups"]), samples=len(times),
                hz=[min(rates), max(rates)], max_gap_ms=max(gaps)*1000, stage_hz=rates[-1],
                stage_s=meta["end"]-meta["start"], stage_j=joules,
                valid=min(rates) >= 90 and max(rates) <= 110 and max(gaps) <= .05)


def text_metrics(record, width):
    obs = record["observations"]
    check(len(obs) == record["n"] == 2048, "positions")
    check(len(record["windows"]) == len(obs)//width, "windows")
    for i, window in enumerate(record["windows"]):
        for values, saved in zip(zip(*obs[i*width:(i+1)*width], strict=True), window, strict=True):
            same(mean(values), saved)
    raw, fitted, kl, agree = map(mean, zip(*obs, strict=True))
    for value, field in zip((math.exp(raw), math.exp(fitted), kl, 100*agree),
                            ("ppl", "cal", "kl", "top1"), strict=True):
        same(value, record[field])
    return dict(nll=raw, fitted_nll=fitted, **{k: record[k] for k in ("ppl", "cal", "kl", "top1", "temperature")})


def depth_metrics(record, data, arm):
    pred, loss = record["pred"], record["loss"]
    check(len(pred) == len(loss) == 2048 and all(math.isfinite(x) and x >= 0 for x in loss), arm)
    check(all(0 <= idx < 32 for idx in pred), "predicted class")
    hits = [int(a == b) for a, b in zip(pred, data["labels"], strict=True)]
    hard = [v for v, h in zip(hits, data["hops"], strict=True) if h > 2]
    if arm in ("A", "B", "C"):
        rate = float(arm == "A")
    else:
        flags = record["deep"]
        check(len(flags) == 2048 and set(flags) <= {0, 1}, "decision flags")
        rate = 1-mean(flags)
    per_hop = []
    for hop in range(1, 5):
        ids = [j for j, value in enumerate(data["hops"]) if value == hop]
        per_hop.append(dict(correct=sum(hits[j] for j in ids), n=len(ids),
                            unique=len({pred[j] for j in ids}),
                            exits=(sum(1-flags[j] for j in ids) if "deep" in record else None)))
    return dict(nll=mean(loss), accuracy=mean(hits), hard=mean(hard), early=rate, hops=per_hop)


def audit(stage):
    base = ROOT / ("experiment-"+stage)
    data, meta = (json.loads(base.with_suffix(ext).read_text()) for ext in (".json", ".nvml.json"))
    main = {"lens": "rank8", "pilot": "pilot"}.get(stage, "innovation")
    depth = stage.isdigit()
    arms = ARMS["depth" if depth else stage].split()
    rows = data["runs"]
    q = data["quality"]
    check(set(q) == set(arms) == set(data["paired"]), stage)
    check(len(meta["warmups"]) == (9 if depth else 0), "warmup count")
    check(all(x["tokens"] == 512 for x in meta["warmups"]), "warmup queries")
    expected = [(i, arm) for i in range(len(arms)) for arm in arms[i:]+arms[:i]]
    check([(x["round"], x["arm"]) for x in rows] == expected, "rotation")
    check(all(x["tokens"] == (2048 if depth else 64) for x in rows), "work count")
    trace = audit_trace(base, meta, rows)
    if depth:
        check(all(0 <= y < 32 for y in data["labels"]), "labels")
        check(len(set(data["splits"])) == 4 and set(data["hops"]) <= {1, 2, 3, 4}, "histories")
    else:
        plan = [(32768,16,256), (24576,2,256), (212992,8,256)] if stage == "lens" else [
            (65536,128,257), (32768,8,257), (131072,32,257)]
        check([tuple(v[1:4]) for v in data["inputs"]] == plan, "split plan")
        check([v[0] for v in data["inputs"]] == ["train", "validation", "test"], "split order")
        corpus = json.loads((ROOT/"inputs.json").read_text())["projection"]["corpus"]
        check(all(v[4] == corpus[v[0]] for v in data["inputs"]), "corpus digest")
        check(all(len(v["ids"]) == 64 for v in rows), "emissions")
    runs = {k: [x for x in rows if x["arm"] == k] for k in arms}
    summary, pairs = {}, {}
    for key in arms:
        control = runs[key]
        metrics = depth_metrics(q[key], data, key) if depth else text_metrics(q[key], 256 if stage == "lens" else 64)
        metrics["median_tps"] = median(x["tps"] for x in control)
        metrics["median_per_j"] = median(x["energy_tok_per_j"] for x in control)
        summary[key] = metrics
        paired = list(zip(runs[main], control, strict=True))
        ratios = dict(latency=[b["tps"]/a["tps"] for a,b in paired],
                      speed=[a["tps"]/b["tps"] for a,b in paired],
                      tok_per_j=[a["energy_tok_per_j"]/b["energy_tok_per_j"] for a,b in paired])
        check({k: median(v) for k,v in ratios.items()} == data["paired"][key], "ratios")
        if not depth:
            ratios["changed_ids"] = [sum(i != j for i,j in zip(a["ids"], b["ids"], strict=True))
                                     for a,b in paired]
            ratios["windows"] = [[x-y for x,y in zip(u,v,strict=True)] for u,v in
                                 zip(q[main]["windows"], q[key]["windows"], strict=True)]
        pairs[key] = ratios
    gates = decide(data, stage)
    gates["hardware"] = (meta["success"] and trace["live_bytes"] == 0 and
                         trace["peak_mib"] <= 5939 and trace["post_mib"] < 50 and
                         trace["post_util"] == 0)

    result = dict(outcome="PASS" if all(gates.values()) else "FAIL", gates=gates, telemetry=trace,
                  metrics=summary, medians=data["paired"], vectors=pairs)
    if not depth:
        result["wins"] = [sum(v[i] < 0 for v in pairs["raw"]["windows"]) for i in range(3)]
        result["kl_reduction"] = 1-q[main]["kl"]/q["raw"]["kl"]
        result["nll_reduction"] = math.log(q["raw"]["ppl"]/q[main]["ppl"])
        result["local"] = data["transfer" if stage == "pilot" else "local_mse"]
    return result


def tail():
    base = ROOT / "reference-lens"
    ref = json.loads(base.with_suffix(".json").read_text())
    meta = json.loads(base.with_suffix(".nvml.json").read_text())
    trace = audit_trace(base, meta, [])
    lens = json.loads((ROOT/"experiment-lens.json").read_text())
    check(ref["inputs"] == lens["inputs"][-1:] and len(ref["loss"]) == 2048, "reference")
    check(all(math.isfinite(x) and x >= 0 for x in ref["loss"]), "reference losses")
    order = sorted(range(2048), key=lambda i: (-ref["loss"][i], i))
    q = lens["quality"]
    def terms(indices):
        a, b = (q[k]["observations"] for k in ("rank8", "raw"))
        nll, kl = [math.fsum(a[i][field]-b[i][field] for i in indices)/2048 for field in (0, 2)]
        return dict(n=len(indices), nll=nll, kl=kl, label=nll-kl)
    return dict(telemetry=trace, indices=order[:21], tail=terms(order[:21]),
                bulk=terms(order[21:]), total=terms(order))


if __name__ == "__main__":
    result = {k: audit(k) for k in STAGES}
    result["reference"] = tail()
    print(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")))
