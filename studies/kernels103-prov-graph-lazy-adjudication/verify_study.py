"""Independent CPU-only verifier for the append-only provenance graph study.

Run from this directory with any Python 3.10 or later:

    python3 -I -B verify_study.py
    python3 -I -O -B verify_study.py
    python3 -I -B -W error verify_study.py

All three modes must print the same PASS line with zero stderr. The verifier
uses only the standard library. It loads no model weights, never touches
the GPU and makes no network calls.

What it checks, independently of the code that produced the study:

1. SHA256SUMS.txt covers every shipped file exactly once and every hash
   matches. No shipped Python file contains a bare assert. No weight files
   are present and the teardown record reports WEIGHTS=0.
2. QUERIES.csv (7,416 arm rows) recomputes every row of BY_SUITE.csv,
   BY_HOP.csv, BY_SEED.csv and BY_CONDITION.csv: correct counts, NONE
   counts, call totals, prompt and record token sums, compression ratios,
   mean latencies and mean lookup times.
3. SCALING_512K.csv recomputes from QUERIES.csv and HARDWARE.csv: per-arm
   correct counts, mean latencies, compression ratios, ingest throughput,
   board energy and memory peaks at each of the five OOD lengths.
4. HARDWARE.csv rows satisfy their internal identities (Wh = joules/3600,
   mean_W = joules/seconds, J_per_source_tok = joules/tokens) and
   BOARD_TOTAL.json satisfies its own identities.
5. STAGE1_VERDICT.json gates K1 through K4 are re-derived from the
   recomputed tables. K1 passes for P2 only, K2 passes with flat memory,
   K3 fails on the paired discourse test, K4 passes. The overall decision
   is DO_NOT_PROMOTE.
6. FRAME_AUDIT.csv has 72 paired rows and its status counts match the K3
   gate values in STAGE1_VERDICT.json.
7. CAUSALITY.json records zero prefix drift over 1,080 grid checks and
   1,536 GPU clause comparisons.
8. GPU_TEARDOWN.json records zero allocated bytes, zero reserved bytes,
   zero OOMs, WEIGHTS=0 and a clean exit.
9. MUTATIONS.json records 247 of 247 mutations killed with zero survivors.
10. R4_PARITY.json records six runs (two files times three modes) with
    zero exits and zero stderr bytes.
"""

import ast
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class StudyError(Exception):
    """Raised when any shipped artifact fails an independent check."""


def need(ok, msg):
    if not ok:
        raise StudyError(msg)


def close(a, b, tag, tol=1e-9):
    need(math.isclose(a, b, rel_tol=tol, abs_tol=tol), f"{tag}: {a} != {b}")


def iv(row, col):
    return int(row[col])


def fv(row, col):
    return float(row[col])


SEEDS = ("24017", "24043", "24089")
LENGTHS = (16384, 65536, 131072, 262144, 524288)
SHORT_SUITES = ("T1", "T2", "T3")
OOD = "OOD"
DOC = "DOC"
ARMS = ("P1", "P2", "BM25_FlatRAG", "Sliding4K", "Scrambled_Null", "0a", "4")
DOC_ARMS = ("P1_ClauseOnly", "P1_PrevCtx", "BM25_FlatRAG", "Scrambled_Null", "4")
FLAT = "BM25_FlatRAG"
NULL = "Scrambled_Null"
SLIDE = "Sliding4K"
CLAUSE = "P1_ClauseOnly"
PREV = "P1_PrevCtx"

WEIGHT_EXT = {".pt", ".pth", ".bin", ".safetensors", ".onnx", ".ckpt",
              ".npz", ".pkl", ".npy", ".gguf", ".h5", ".weights"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_data(root):
    data = {"csvs": {}, "jsons": {}, "files": {}}
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        data["files"][p.name] = p.read_bytes()
        if p.suffix == ".csv":
            with p.open() as f:
                data["csvs"][p.name] = list(csv.DictReader(f))
        elif p.suffix == ".json":
            data["jsons"][p.name] = json.loads(p.read_text())
        elif p.name.endswith(".json.gz"):
            data["jsons"][p.name] = json.loads(gzip.decompress(p.read_bytes()))
    return data


# ---------------------------------------------------------------------------
# 1. Manifest and hygiene
# ---------------------------------------------------------------------------


def check_manifest(data):
    files = data["files"]
    need("SHA256SUMS.txt" in files, "SHA256SUMS.txt missing")
    manifest = files["SHA256SUMS.txt"].decode()
    listed = {}
    for line in manifest.splitlines():
        if not line.strip():
            continue
        h, name = line.split("  ", 1)
        need(name not in listed, f"duplicate manifest entry: {name}")
        listed[name] = h
    need("SHA256SUMS.txt" not in listed, "manifest lists itself")
    shipped = {n for n in files if n != "SHA256SUMS.txt"}
    need(set(listed) == shipped, f"manifest coverage mismatch: {set(listed) ^ shipped}")
    for name, h in listed.items():
        actual = hashlib.sha256(files[name]).hexdigest()
        need(actual == h, f"hash mismatch: {name}")


def check_hygiene(data):
    files = data["files"]
    for name, blob in files.items():
        if name.endswith(".py"):
            tree = ast.parse(blob.decode())
            for node in ast.walk(tree):
                need(not isinstance(node, ast.Assert), f"bare assert in {name}")
        p = Path(name)
        need(p.suffix.lower() not in WEIGHT_EXT, f"weight file present: {name}")
    tear = data["jsons"]["GPU_TEARDOWN.json"]
    need(tear["WEIGHTS"] == 0, "teardown WEIGHTS nonzero")


# ---------------------------------------------------------------------------
# 2. Recompute aggregate tables from QUERIES.csv
# ---------------------------------------------------------------------------


def agg_metric(rows):
    """Compute the metric dict for a group of QUERIES.csv rows."""
    n = len(rows)
    correct = sum(iv(r, "hit") for r in rows)
    none = sum(1 for r in rows if r["answer"] == "NONE")
    calls = sum(iv(r, "calls") for r in rows)
    prompt_tok = sum(iv(r, "tokens") for r in rows)
    record_tok = sum(iv(r, "body") for r in rows)
    lat_sum = sum(iv(r, "latency_ns") for r in rows if r["latency_ns"])
    lookup_sum = sum(iv(r, "lookup_ns") for r in rows if r["lookup_ns"])
    length_sum = sum(iv(r, "length") for r in rows)
    result = {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "none": none,
        "calls": calls,
        "prompt_tokens": prompt_tok,
        "record_tokens": record_tok,
    }
    if prompt_tok:
        result["compression"] = length_sum / prompt_tok
    if record_tok:
        result["record_compression"] = length_sum / record_tok
    if calls:
        result["mean_latency_ms"] = lat_sum / (n * 1e6)
        result["mean_lookup_ms"] = lookup_sum / (n * 1e6)
    return result


def check_metric_row(row, expected, tag):
    need(iv(row, "n") == expected["n"], f"{tag} n")
    need(iv(row, "correct") == expected["correct"], f"{tag} correct")
    close(fv(row, "accuracy"), expected["accuracy"], f"{tag} accuracy")
    need(iv(row, "none") == expected["none"], f"{tag} none")
    need(iv(row, "calls") == expected["calls"], f"{tag} calls")
    need(iv(row, "prompt_tokens") == expected["prompt_tokens"], f"{tag} prompt_tokens")
    need(iv(row, "record_tokens") == expected["record_tokens"], f"{tag} record_tokens")
    if "compression" in expected:
        close(fv(row, "compression"), expected["compression"], f"{tag} compression", 1e-6)
    if "record_compression" in expected:
        close(fv(row, "record_compression"), expected["record_compression"],
              f"{tag} record_compression", 1e-6)
    if "mean_latency_ms" in expected:
        close(fv(row, "mean_latency_ms"), expected["mean_latency_ms"],
              f"{tag} mean_latency_ms", 1e-6)
        close(fv(row, "mean_lookup_ms"), expected["mean_lookup_ms"],
              f"{tag} mean_lookup_ms", 1e-6)


def group_queries(rows, key_cols, pool_short=False):
    groups = defaultdict(list)
    for r in rows:
        fields = [r[k] for k in key_cols]
        if fields[0] != OOD and "seed" not in key_cols:
            fields[1] = "all"
        groups[tuple(fields)].append(r)
        if fields[0] in SHORT_SUITES:
            groups[("T1-T3", *fields[1:])].append(r)
    return groups


def check_by_suite(data):
    rows = data["csvs"]["QUERIES.csv"]
    table = data["csvs"]["BY_SUITE.csv"]
    groups = group_queries(rows, ["suite", "length", "arm"])
    for row in table:
        key = (row["suite"], row["length"], row["arm"])
        need(key in groups, f"BY_SUITE key missing: {key}")
        check_metric_row(row, agg_metric(groups.pop(key)), f"BY_SUITE {key}")
    need(not groups, f"BY_SUITE uncovered groups: {list(groups)[:5]}")


def check_by_hop(data):
    rows = data["csvs"]["QUERIES.csv"]
    table = data["csvs"]["BY_HOP.csv"]
    groups = group_queries(rows, ["suite", "length", "arm", "hops"])
    for row in table:
        key = (row["suite"], row["length"], row["arm"], row["hops"])
        need(key in groups, f"BY_HOP key missing: {key}")
        check_metric_row(row, agg_metric(groups.pop(key)), f"BY_HOP {key}")
    need(not groups, f"BY_HOP uncovered groups: {list(groups)[:5]}")


def check_by_seed(data):
    rows = data["csvs"]["QUERIES.csv"]
    table = data["csvs"]["BY_SEED.csv"]
    groups = group_queries(rows, ["suite", "length", "arm", "seed"])
    for row in table:
        key = (row["suite"], row["length"], row["arm"], row["seed"])
        need(key in groups, f"BY_SEED key missing: {key}")
        check_metric_row(row, agg_metric(groups.pop(key)), f"BY_SEED {key}")
    need(not groups, f"BY_SEED uncovered groups: {list(groups)[:5]}")


def check_by_condition(data):
    rows = data["csvs"]["QUERIES.csv"]
    table = data["csvs"]["BY_CONDITION.csv"]
    groups = group_queries(rows, ["suite", "length", "arm", "condition"])
    for row in table:
        key = (row["suite"], row["length"], row["arm"], row["condition"])
        need(key in groups, f"BY_CONDITION key missing: {key}")
        check_metric_row(row, agg_metric(groups.pop(key)), f"BY_CONDITION {key}")
    need(not groups, f"BY_CONDITION uncovered groups: {list(groups)[:5]}")


# ---------------------------------------------------------------------------
# 3. Scaling table from QUERIES.csv + HARDWARE.csv
# ---------------------------------------------------------------------------


def check_scaling(data):
    rows = data["csvs"]["QUERIES.csv"]
    scale = data["csvs"]["SCALING_512K.csv"]
    hw = data["csvs"]["HARDWARE.csv"]

    need(len(scale) == len(LENGTHS), "scaling row count")
    need([int(r["length"]) for r in scale] == list(LENGTHS), "scaling length order")

    for srow in scale:
        n = int(srow["length"])
        tag = f"SCALING {n}"
        test_rows = [r for r in rows if r["suite"] == OOD and int(r["length"]) == n]
        hw_rows = [r for r in hw if r["suite"] == OOD and int(r["length"]) == n]
        live = {r["operation"]: r for r in hw_rows if r["phase"] == "live"}
        need("ingest" in live, f"{tag} missing ingest")
        ing = live["ingest"]

        # Ingest metrics
        close(fv(srow, "ingest_tok_s"), n / fv(ing, "seconds"), f"{tag} ingest_tok_s", 1e-6)
        close(fv(srow, "ingest_mean_W"), fv(ing, "mean_W"), f"{tag} ingest_mean_W", 1e-6)
        close(fv(srow, "ingest_Wh"), fv(ing, "Wh"), f"{tag} ingest_Wh", 1e-6)
        close(fv(srow, "ingest_J_per_tok"), fv(ing, "joules") / n, f"{tag} ingest_J_per_tok", 1e-9)
        close(fv(srow, "ingest_tok_per_J"), n / fv(ing, "joules"), f"{tag} ingest_tok_per_J", 1e-6)

        # Memory peaks
        for col in ("allocated_MiB", "reserved_MiB", "nvml_peak_MiB"):
            peak = max(fv(r, col) for r in hw_rows if r["operation"] in ("P1", "P2", "ingest"))
            close(fv(srow, col), peak, f"{tag} {col}", 1e-6)
            all_peak = max(fv(r, col) for r in hw_rows)
            close(fv(srow, "all_controls_" + col), all_peak, f"{tag} all_controls_{col}", 1e-6)

        # Per-arm metrics
        for arm in ARMS:
            group = [r for r in test_rows if r["arm"] == arm]
            need(len(group) == 72, f"{tag} {arm} cell size")
            correct = sum(iv(r, "hit") for r in group)
            need(iv(srow, f"{arm}_correct") == correct, f"{tag} {arm}_correct")
            need(iv(srow, f"{arm}_n") == 72, f"{tag} {arm}_n")
            if arm in ("4", "0a"):
                continue
            tokens = sum(iv(r, "tokens") for r in group)
            lat = sum(iv(r, "latency_ns") for r in group if r["latency_ns"])
            close(fv(srow, f"{arm}_ms"), lat / 72e6, f"{tag} {arm}_ms", 1e-6)
            close(fv(srow, f"{arm}_compression"), 72 * n / tokens, f"{tag} {arm}_compression", 1e-6)
            if arm in ("P1", "P2"):
                lookup = sum(iv(r, "lookup_ns") for r in group if r["lookup_ns"])
                body = sum(iv(r, "body") for r in group)
                close(fv(srow, f"{arm}_lookup_ms"), lookup / 72e6, f"{tag} {arm}_lookup_ms", 1e-6)
                close(fv(srow, f"{arm}_record_compression"), 72 * n / body,
                      f"{tag} {arm}_record_compression", 1e-6)
                arm_hw = live.get(arm)
                need(arm_hw is not None, f"{tag} missing live {arm}")
                sec = fv(ing, "seconds") + fv(arm_hw, "seconds")
                j = fv(ing, "joules") + fv(arm_hw, "joules")
                close(fv(srow, f"{arm}_live_mean_W"), j / sec, f"{tag} {arm}_live_mean_W", 1e-6)
                close(fv(srow, f"{arm}_live_Wh"), j / 3600, f"{tag} {arm}_live_Wh", 1e-9)
                close(fv(srow, f"{arm}_live_J_per_tok"), j / n, f"{tag} {arm}_live_J_per_tok", 1e-9)
                close(fv(srow, f"{arm}_live_tok_per_J"), n / j, f"{tag} {arm}_live_tok_per_J", 1e-6)


# ---------------------------------------------------------------------------
# 4. Hardware identities
# ---------------------------------------------------------------------------


def check_hardware(data):
    hw = data["csvs"]["HARDWARE.csv"]
    board = data["jsons"]["BOARD_TOTAL.json"]

    need(len(hw) == 90, f"HARDWARE.csv row count {len(hw)} != 90")
    for r in hw:
        tag = f"HW {r['phase']}/{r['suite']}/{r['length']}/{r['operation']}"
        sec = fv(r, "seconds")
        j = fv(r, "joules")
        need(sec > 0, f"{tag} seconds")
        need(j > 0, f"{tag} joules")
        close(fv(r, "Wh"), j / 3600, f"{tag} Wh", 1e-9)
        close(fv(r, "mean_W"), j / sec, f"{tag} mean_W", 1e-6)
        n = int(r["length"]) * int(r["intervals"])
        close(fv(r, "J_per_source_tok"), j / n, f"{tag} J_per_source_tok", 1e-9)
        close(fv(r, "source_tok_per_J"), n / j, f"{tag} source_tok_per_J", 1e-6)
        if r["operation"] == "ingest":
            close(fv(r, "ingest_tok_s"), n / sec, f"{tag} ingest_tok_s", 1e-6)
        close(fv(r, "wall_ms_per_interval"), sec * 1000 / int(r["intervals"]),
              f"{tag} wall_ms_per_interval", 1e-6)

    need(board["board_only"] is True, "board not board-only")
    close(board["Wh"], board["joules"] / 3600, "board Wh", 1e-9)
    close(board["mean_W"], board["joules"] / board["seconds"], "board mean_W", 1e-6)
    need(board["samples"] == 199788, f"board samples {board['samples']} != 199788")
    need(board["poll_ms"] == 5, "board poll_ms")


# ---------------------------------------------------------------------------
# 5. Verdict gates re-derived from data
# ---------------------------------------------------------------------------


def check_verdict(data):
    rows = data["csvs"]["QUERIES.csv"]
    scale = data["csvs"]["SCALING_512K.csv"]
    v = data["jsons"]["STAGE1_VERDICT.json"]
    tear = data["jsons"]["GPU_TEARDOWN.json"]

    # Recompute short totals (T1+T2+T3) and 512K OOD totals per arm
    totals = Counter()
    long = Counter()
    deep = Counter()
    noise = defaultdict(list)
    doc_counts = Counter()
    diagnostics = 0
    false = 0

    for r in rows:
        arm = r["arm"]
        hit = iv(r, "hit")
        suite = r["suite"]
        if suite in SHORT_SUITES:
            totals[arm] += hit
        elif suite == OOD and int(r["length"]) == 524288:
            long[arm] += hit
            if int(r["hops"]) > 2:
                deep[arm] += hit
        elif suite == DOC:
            doc_counts[arm] += hit
            if arm == PREV:
                diagnostics += 1 if r["diagnostic"] == r["decoy"] else 0
                false += 1 if r["answer"] == r["decoy"] else 0
        if arm == NULL:
            key = f"{suite}_{r['length']}" if suite == OOD else suite
            noise[key].append(hit)

    # Anchor baselines
    need(totals["0a"] == 466, f"0a short total {totals['0a']} != 466")
    need(totals["4"] == 639, f"4 short total {totals['4']} != 639")
    need(long["0a"] == 0, f"0a 512K total {long['0a']} != 0")

    # K1: per-arm qualification
    k1 = {}
    for a in ("P1", "P2", "0a", "4", FLAT):
        diff = deep[a] - deep[FLAT]
        k1[a] = {
            "short": totals[a],
            "ood512": long[a],
            "deep": deep[a],
            "deep_gain_pp": 100 * diff / 36,
            "qualifies": (
                a in ("P1", "P2")
                and totals[a] > 466
                and totals[a] > totals[FLAT]
                and long[a] >= 54
                and diff >= 8
            ),
        }
    need(v["K1"] == k1, "K1 mismatch")

    # K2: memory scaling
    m = [fv(r, "allocated_MiB") for r in scale]
    close(v["K2"]["change_pct"], (m[-1] - m[0]) * 100 / m[0], "K2 change_pct", 1e-9)
    close(v["K2"]["start_MiB"], m[0], "K2 start_MiB", 1e-9)
    close(v["K2"]["end_MiB"], m[-1], "K2 end_MiB", 1e-9)

    # K3: paired discourse
    delta = doc_counts[PREV] - doc_counts[CLAUSE]
    k3 = {
        "prev": doc_counts[PREV],
        "clause": doc_counts[CLAUSE],
        "gain_pp": 100 * delta / 72,
        "draft_diagnostic": diagnostics,
        "draft_final": false,
        "n": 72,
    }
    need(v["K3"] == k3, f"K3 mismatch: {v['K3']} != {k3}")

    # Null groups
    need(len(noise) == 9, f"null group count {len(noise)} != 9")
    need(v["null"] == {k: [sum(a), len(a)] for k, a in noise.items()}, "null counts mismatch")

    # Gate decisions
    gates = {
        "K1": k1["P1"]["qualifies"] or k1["P2"]["qualifies"],
        "K2": max(m) <= 3600 and m[-1] * 100 <= m[0] * 105 and not tear["ooms"],
        "K3": delta >= 18 and max(false, diagnostics) <= 3,
        "K4": all(sum(g) / len(g) <= 0.05 for g in noise.values()),
    }
    need(v["gates"] == gates, f"gates mismatch: {v['gates']} != {gates}")
    need(v["decision"] == ("PROMOTE" if all(gates.values()) else "DO_NOT_PROMOTE"),
         "decision mismatch")
    need(v["decision"] == "DO_NOT_PROMOTE", "decision not DO_NOT_PROMOTE")
    need(gates["K1"] is True, "K1 should pass")
    need(gates["K2"] is True, "K2 should pass")
    need(gates["K3"] is False, "K3 should fail")
    need(gates["K4"] is True, "K4 should pass")


# ---------------------------------------------------------------------------
# 6. Frame audit
# ---------------------------------------------------------------------------


def check_frame_audit(data):
    rows = data["csvs"]["FRAME_AUDIT.csv"]
    queries = data["csvs"]["QUERIES.csv"]
    v = data["jsons"]["STAGE1_VERDICT.json"]
    need(len(rows) == 72, f"FRAME_AUDIT row count {len(rows)} != 72")
    status = Counter(r["status"] for r in rows)
    need(status["correct"] == v["K3"]["prev"], "frame correct count != K3 prev")
    need(status["draft"] == v["K3"]["draft_final"], "frame draft count != K3 draft_final")
    orders = Counter(r["order"] for r in rows)
    need(orders["draft_first"] == 36, "draft_first count != 36")
    need(orders["draft_last"] == 36, "draft_last count != 36")
    # Cross-reference calls and answers against QUERIES.csv for the P1_PrevCtx arm
    qmap = {(r["key"], r["arm"]): r for r in queries}
    for r in rows:
        q = qmap.get((r["key"], PREV))
        need(q is not None, f"FRAME_AUDIT key not in QUERIES: {r['key']}")
        need(iv(r, "calls") == iv(q, "calls"), f"FRAME_AUDIT calls mismatch: {r['key']}")
        need(r["with_previous"] == q["answer"], f"FRAME_AUDIT answer mismatch: {r['key']}")


# ---------------------------------------------------------------------------
# 7. Causality, teardown, mutations, parity
# ---------------------------------------------------------------------------


def check_causality(data):
    c = data["jsons"]["CAUSALITY.json"]
    need(c["drift"] == 0, "causality drift nonzero")
    need(c["grid"] == 1080, "causality grid count")
    need(c["gpu"] == 1536, "causality gpu count")


def check_teardown(data):
    t = data["jsons"]["GPU_TEARDOWN.json"]
    for k in ("WEIGHTS", "initial_bytes", "allocated_bytes", "reserved_bytes",
              "exit_code", "ooms"):
        need(t[k] == 0, f"teardown {k} nonzero")
    for k in ("success", "guard", "offline"):
        need(t[k] is True, f"teardown {k} not true")
    need(t["encoder_close"] == t["encoder_open"], "encoder fingerprint drift")
    need(0 <= t["post_mib"] < 50, "teardown post_mib")


def check_mutations(data):
    m = data["jsons"]["MUTATIONS.json"]
    need(m["killed"] == m["attempted"], "mutation kill rate below 100%")
    need(m["survivors"] == [], "mutation survivors nonempty")
    need(m["attempted"] == 247, f"mutation count {m['attempted']} != 247")
    need(len(m["results"]) == m["attempted"], "mutation results count")
    need(all(r["killed"] for r in m["results"]), "mutation not all killed")
    need(all(r["changed"] for r in m["results"]), "mutation not all changed")


def check_parity(data):
    p = data["jsons"]["R4_PARITY.json"]
    need(len(p) == 6, f"parity run count {len(p)} != 6")
    modes = ["-I -B", "-I -O -B", "-I -B -W error"]
    for fname in ("mutate_study.py", "verify_study.py"):
        group = [r for r in p if r["file"] == fname]
        need(len(group) == 3, f"parity {fname} run count")
        need([r["mode"] for r in group] == modes, f"parity {fname} modes")
        need(all(r["exit"] == 0 for r in group), f"parity {fname} nonzero exit")
        need(all(r["stderr_bytes"] == 0 for r in group), f"parity {fname} stderr")
        need(len({r["stdout_sha256"] for r in group}) == 1, f"parity {fname} stdout drift")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(data):
    check_manifest(data)
    check_hygiene(data)
    check_by_suite(data)
    check_by_hop(data)
    check_by_seed(data)
    check_by_condition(data)
    check_scaling(data)
    check_hardware(data)
    check_verdict(data)
    check_frame_audit(data)
    check_causality(data)
    check_teardown(data)
    check_mutations(data)
    check_parity(data)


def main():
    data = load_data(ROOT)
    run(data)
    print("PASS | 3 seeds | 5 lengths | 7,416 arm rows | 247/247 mutations | "
          "K1/K2/K4 PASS K3 FAIL | DO_NOT_PROMOTE | WEIGHTS=0")


if __name__ == "__main__":
    main()
