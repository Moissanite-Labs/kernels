"""Compare published end-to-end times against a retrospective ball activity probe.

#56 compares whole v5.1 and v6 engines, including changes to centers and pivots.
#57 isolates the box on GPU-resident Metal. Both use full lengths and 32-token
clusters. Neither source times the adaptive policy or supplies per-block masks.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

EXTRACT = Path(__file__).with_name("receipts.json")
SOURCES = {
    56: ("bdca1932f0177c517a40e393c1b6db8d16cf4da0", "wd-csd-v6/GPU_BENCH_RESULTS_V6.json",
         "78414e2af74fc26d5a10e522c04aa41b84bcfc24542e0b8549e6543e9d872c2a"),
    57: ("330d834c3586949847fd1eec7b0af3d9f077280a", "m1max-wdcsd-v5-1-metal/data/wdcsd_v5_1_boxed_hybrid.csv",
         "b4102b5e8e26343a8cef2ce02055b952ab03b2c241a42562d0ee75ff000a2fa2"),
}
COLUMNS = ["pr", "workload", "n", "mode", "kv", "hq", "ball_active", "hybrid_active",
           "ball_e2e_ns", "hybrid_e2e_ns", "box_only_active"]
K8V4 = "int8k_int4v"
# #56 bench_wd_csd_v6_gpu.py sets HQ=32 for synthetic, checks HQ=24 for Dory.
CASES = {
    56: {"isotropic_passkey": [8, 32, 128], "anisotropic_outlier_128k": [128],
         "onesided_skewed_128k": [128], "dory2_4b_l5_nope": [8]},
    57: {"synth_passkey": [128], "aniso65_outlier": [128], "dory_l5_real": [8, 32, 128, 512]},
}
EXPECTED = {(pr, name, size * 1024, mode, kv, 24 if name.startswith("dory") else 32)
            for pr, cases in CASES.items() for name, sizes in cases.items() for size in sizes
            for mode in ("AB" if pr == 56 else "B") for kv in ((K8V4, "bf16") if pr == 56 else (K8V4,))}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rebuild(root):
    pairs = {}

    def add(key, arm, active, us):
        row = pairs.setdefault(key, {})
        require(key in EXPECTED and arm not in row, f"unexpected or duplicate {key} {arm}")
        ns = Decimal(us) * 1000
        require(ns == int(ns), "inexact timing conversion")
        row[arm] = int(active), int(ns)

    def read(pr):
        _, path, digest = SOURCES[pr]
        raw = (root / path).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"SHA256 mismatch for {path}")
        return raw.decode("utf-8")

    for r in json.loads(read(56), parse_float=Decimal)["records"]:
        if "anchor_mode" not in r:
            continue
        name, n, engine = r["suite"], r["n"], r["engine"]
        require(r["total_certificate_violations"] == 0 and r["cuda_graph_bit_exact"]
                and r["total_clusters"] * 32 == n, "invalid RTX receipt")
        key = (56, name, n, r["anchor_mode"][-1], r["kv_kind"], 24 if name.startswith("dory") else 32)
        add(key, {"v5_1": "ball", "v6": "hybrid"}[engine], r["active_clusters_total"], r["end_to_end_graph_us"])

    holdout = []
    for r in csv.DictReader(read(57).splitlines()):
        if r["pipeline"] != "gpu_resident_v51":
            continue
        if r["regime"] == "gpu_vs_amx":
            if r["workload"] == "synth_passkey" and int(r["N"]) == 524288:
                holdout.append((r["box_mode"], int(r["active_clusters_total"])))
            continue
        require(r["cert_violations"] == "0" and r["gpuph_p6_locked"] == "1"
                and r["anchor_mode"] == "mode_b", "invalid Metal receipt")
        key = (57, r["workload"], int(r["N"]), "B", K8V4, int(r["Hq"]))
        arm = {"ball_only": "ball", "hybrid_min": "hybrid", "dc_box_only": "box"}[r["box_mode"]]
        add(key, arm, r["active_clusters_total"], r["e2e_us"])

    require(sorted(holdout) == [("ball_only", 3530), ("hybrid_min", 3530)], "512K receipt drift")
    rows = []
    for key in sorted(EXPECTED):
        arms = pairs.get(key, {})
        require(set(arms) == ({"ball", "hybrid"} if key[0] == 56 else {"ball", "hybrid", "box"}),
                f"incomplete pair {key}")
        a, b = arms["ball"], arms["hybrid"]
        rows.append([*key, a[0], b[0], a[1], b[1], arms["box"][0] if "box" in arms else None])
    return rows


def report(rows):
    seen, totals, hits = set(), Counter(), Counter()
    misses = []
    for row in rows:
        key = tuple(row[:6])
        pr, name, n, mode, kv, hq, a, b, ta, tb, box = row
        require(key in EXPECTED and key not in seen, f"unexpected or duplicate {key}")
        seen.add(key)
        count = hq * (n // 32)
        require(all(type(i) is int and 0 < i <= count for i in (a, b)), f"bad counts {key}")
        require(all(type(i) is int and i > 0 for i in (ta, tb)) and ta != tb, f"bad times {key}")
        if pr == 57:
            require(type(box) is int and b <= box <= count and b <= a, f"bad Metal hybrid {key}")
        else:
            require(box is None, "no isolated box on RTX")
        group = (pr, mode, kv)
        totals[group] += 1
        if (2 * a > count) == (tb < ta):
            hits[group] += 1
        else:
            misses.append(f"#{pr} {name} N={n} {mode} {kv} ball={a}/{count} ball/hybrid={ta}/{tb} ns")
    require(seen == EXPECTED, "missing pairs")
    print("Retrospective latency winners with hybrid iff ball activity > 50%")
    for pr, mode, kv in sorted(totals):
        group = (pr, mode, kv)
        print(f"#{pr} {mode} {kv} {hits[group]}/{totals[group]}")
    for miss in misses:
        print("miss", miss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="studies directory containing both pinned receipts")
    args = parser.parse_args()
    raw = EXTRACT.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == "8611a487707abe4534da170757f5b050d3b25a186e5e2a82494bffc68d6ffbb9",
            "receipt extract SHA256 mismatch")
    data = json.loads(raw)
    require(data["columns"] == COLUMNS, "unexpected schema")
    if args.sources:
        require(data["rows"] == rebuild(args.sources), "extract differs from pinned receipts")
    report(data["rows"])


if __name__ == "__main__":
    main()
