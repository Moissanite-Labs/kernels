"""Deterministic reduction of the supervised fused benchmark measurements. No CUDA."""
from pathlib import Path
import statistics
import math
from collections import defaultdict

HERE = Path(__file__).resolve().parent
MODES = ("q115_nearest","q115_truncate","feedback","row_pow2","w8a8")
ARMS = ("spinor_wy", "local_bank", "rope_sdpa", "no_precession", "inside_exit")
ENERGY = ("nvml_avg_power_w","energy_j_per_tok","energy_tok_per_j","energy_wh_run")


def stats(values):
    return dict(mean=statistics.mean(values),std=statistics.stdev(values))


def summarize(row):
    def metrics(v):
        t1,t2,t3 = [v[k] for k in ("bytes","recall","reasoning")]
        a,b = (t1[k]["4"]["bpb"] for k in ("256","1024"))
        return dict(bpb_1x=a,bpb_4x=b,drift=b-a,
                    **{k:x["4"]["accuracy"] for k,x in t2.items()},
                    **{f"{k}_{depth}":x["accuracy"] for k,sub in t3.items() for depth,x in sub.items()})
    fp = row["eval"]["fp32"]
    base = metrics(fp)
    row["metrics"] = dict(**base,lambda_L=statistics.mean(row["lambda_L"].values()),
        kick_recovery_pct=statistics.mean(row["kick_recovery_pct"].values()),
        **{k:row[k] for k in ("updates","tokens_per_s","peak_vram_mib",*ENERGY)})
    row["degradation"] = {}
    sites = defaultdict(lambda:dict(values=0,saturation=0,nonfinite=0))
    for mode,v in row["eval"].items():
        for name,site in v["audit"].items():
            if not isinstance(site,dict) or "saturation" not in site:
                continue
            group = ("linear" if name.startswith("linear_") else "sphere" if name.startswith("sphere_") else name)
            for key in sites[group]:
                sites[group][key] += site[key]
        if mode=="fp32":
            continue
        scored = metrics(v)
        db = max(v["bytes"][k]["4"]["bpb"]-x["4"]["bpb"] for k,x in fp["bytes"].items())
        loss = max(x["accuracy"]-v[task][k][d]["accuracy"]
                   for task in ("recall","reasoning") for k,sub in fp[task].items()
                   if k not in ("decoy_1","permutation") for d,x in sub.items() if d!="1")
        row["degradation"][mode] = dict(max_bpb_loss=db,max_accuracy_loss=loss,
            **{key:scored[key]-base[key] for key in base})
    row["stores"] = dict(sites)
    row["saturations"] = sum(x["saturation"] for x in sites.values())
    row["nonfinite"] = row["train_nonfinite"]+sum(x["nonfinite"] for x in sites.values())+sum(
        v["workspace_nonfinite"] for v in row["eval"].values())


def reduce_rows(data):
    runs = data["runs"]
    seeds = data["seeds"]
    arms = data["arms"]
    lookup = {(r["seed"],r["arm"]):r for r in runs}
    if len(runs)!=15 or len(lookup)!=15 or not data.get("worker_complete"):
        raise RuntimeError("Campaign incomplete")
    for row in runs:
        summarize(row)
    data["summary"] = {}
    for arm in arms:
        rows = [lookup[s,arm] for s in seeds]
        data["summary"][arm] = {key:stats([r["metrics"][key] for r in rows]) for key in rows[0]["metrics"]}
        for mode in rows[0]["degradation"]:
            data["summary"][arm][mode] = {key:stats([r["degradation"][mode][key] for r in rows])
                                            for key in rows[0]["degradation"][mode]}
    sites = {}
    for key in sorted({k for r in runs for k in r["stores"]}):
        sites[key] = {name:sum(r["stores"].get(key,{}).get(name,0) for r in runs)
                      for name in ("saturation","values","nonfinite")}
    data["stores"] = sites
    data["live_stick"] = {}
    for mode in MODES[:3]:
        rows = [r for r in runs if "live_stick" in r["eval"].get(mode,{}).get("audit",{})]
        counts = {k:sum(r["eval"][mode]["audit"]["live_stick"][k] for r in rows)
                  for k in ("stuck","eligible")}
        paired = {k:statistics.mean(r["degradation"][mode][k]-r["degradation"]["q115_nearest"][k]
                                    for r in rows) for k in ("bpb_1x","bpb_4x","recall_1")}
        data["live_stick"][mode] = dict(**counts,fraction=counts["stuck"]/counts["eligible"],
                                        n=len(rows),delta_from_nearest=paired)
    scalar = [r["eval"]["q115_nearest"]["audit"]["r_stick"] for r in runs if r["arm"]!="rope_sdpa"]
    data["scalar_null"] = {k:sum(x[k] for x in scalar) for k in scalar[0]}
    pairs = [v for item in data["calibration"].values() for v in item["heldout"].values()]
    data["matches"] = sum(p["matched"] for p in pairs)
    data["strict_matches"] = sum(p["strict_match"] for p in pairs)
    flags = {}
    for s in seeds:
        a,b,c,d,e = [lookup[s, arm]["metrics"] for arm in ARMS]
        precision = lookup[s,"spinor_wy"]["degradation"].values()
        fit = data["calibration"][str(s)]
        matched = all(x["matched"] for x in fit["heldout"].values())
        flags[str(s)] = dict(
            byte_modelling=a["bpb_1x"]-c["bpb_1x"]<=.08 and c["bpb_4x"]-a["bpb_4x"]>=.15,
            contraction=matched and all(fit["dt_2p5_finite"].values()) and (
                a["ood_12"]-d["ood_12"]>=.05 or d["bpb_4x"]-a["bpb_4x"]>=.03),
            quantised_storage=all(x["max_bpb_loss"]<=.01 and x["max_accuracy_loss"]<=.005 for x in precision)
               and all(lookup[s,arm]["saturations"]==0 for arm in arms),
            prefix_recall=a["recall_1"]>=.95 and a["recall_4"]>=.8 and b["recall_1"]<=.15
               and max(a["permutation"],a["decoy_1"])<=.10,
            throughput_resources=all(lookup[s,arm]["updates"]>=450 and lookup[s,arm]["train_seconds"]<=60
                   and lookup[s,arm]["tokens_per_s"]>=60000 and lookup[s,arm]["nonfinite"]==0
                   and lookup[s,arm]["peak_reserved_bytes"]<=2.5*2**30 for arm in arms)
               and data["elapsed_s"]<=900 and data["telemetry"]["peak_vram_mib"]<=2560
               and data["teardown_verified"],
            exit_control=a["ood_12"]-e["ood_12"]>=.05 and a["ood_12"]-a["ood_4"]>=.03
               and a["id_4"]-e["id_4"]>=-.01 and all(a["id_4"]-a[f"id_{k}"]<=.01 for k in (8,12)))
    data["seed_flags"] = flags
    data["gates"] = {k:"PASS" if all(row[k] for row in flags.values()) else "FAIL"
                     for k in next(iter(flags.values()))}
    kills = {}
    for s in seeds:
        a,b,c,d = [lookup[s, arm]["metrics"] for arm in ARMS[:-1]]
        kills[str(s)] = dict(
            bytes=a["bpb_1x"]-c["bpb_1x"]>.15 or a["bpb_4x"]>c["bpb_4x"],
            recall=a["recall_1"]<.85 or a["decoy_1"]>.15 or a["recall_1"]-b["recall_1"]<.50,
            precision=any(x["max_bpb_loss"]>.05 or x["max_accuracy_loss"]>.02
                          for x in lookup[s,"spinor_wy"]["degradation"].values()),
            stability=any(a[f"{task}_4"]-a[f"{task}_{k}"]>.03 for k in (8,12) for task in ("id","ood")),
            phase=(sum(a[f"ood_{k}"]-d[f"ood_{k}"] for k in (8,12))/2<=.015
                   if all(x["matched"] for x in data["calibration"][str(s)]["heldout"].values()) else None))
    data["hard_failures"] = kills
    complete = all(r["updates"]>=450 for r in runs) and data["teardown_verified"]
    failed = any(any(v.values()) for v in kills.values())
    passed = all(v=="PASS" for v in data["gates"].values()) and all(x["passed"] for x in data["replay_checks"].values())
    data["verdict"] = ("FALSIFIED" if failed else "PROMOTE" if passed else "PARTIAL") if complete else "PARTIAL"


def validate(data):
    import hashlib
    def require(ok,what):
        if not ok:
            raise RuntimeError(what)
    require(data["seeds"]==[101,202,303] and set(data["arms"])==set(ARMS),
            "arm/seed matrix")
    for name,sha in data["source_sha256"].items():
        source = (HERE/name).read_bytes()
        require(hashlib.sha256(source).hexdigest()==sha,name)
    checks = []
    for row in data["runs"]:
        tag = f"{row['arm']}/{row['seed']}"
        require(row["updates"]==sum(row["steps"].values()) and
                row["tokens"]==row["updates"]*8192,tag+" counters")
        require(all(len(row["losses"][task])==updates for task,updates in row["steps"].items()),
                tag+" loss history")
        require(math.isclose(row["tokens"]/row["train_seconds"],row["tokens_per_s"]) and
                math.isclose(row["energy_j_per_tok"]*row["energy_tok_per_j"],1.) and
                math.isclose(row["energy_wh_run"]*3600,row["train_seconds"]*row["nvml_avg_power_w"]) and
                math.isclose(row["energy_wh_run"]*3600,row["tokens"]*row["energy_j_per_tok"]),tag+" energy")
        for mode,ev in row["eval"].items():
            require(set(ev["bytes"])=={"256","512","1024"} and
                    set(ev["recall"])=={"recall_1","recall_4","recall_8","permutation","decoy_1"} and
                    set(ev["reasoning"])=={"id","ood"},tag+" evaluation coverage")
            for task in ("bytes","recall","reasoning"):
                for case,depths in ev[task].items():
                    for depth,score in depths.items():
                        require(score["n"]==(8192 if task=="bytes" else 32) and
                                score["correct"]/score["n"]==score["accuracy"],tag+" score")
            if mode.startswith("q115") or mode in ("feedback","row_pow2"):
                audit = ev["audit"]
                if row["arm"]!="rope_sdpa":
                    # 3 LM lengths, five recall sets, two reasoning sets. Two blocks per loop.
                    ticks = 2*((3*8192+5*32*1024)*4+2*32*32*12)
                    require(audit["pcs_store"]["values"]==ticks*64*4,tag+" PCS coverage")
                    if row["arm"]!="local_bank":
                        site = "ewald_pow2" if mode=="row_pow2" else "ewald_store"
                        require(audit[site]["values"]==ticks*4*48*32,tag+" Ewald coverage")
            checks.append([tag,mode])
    data["verified_eval_cells"] = len(checks)
