#!/usr/bin/env python3
"""Parse ptxas, cuobjdump SASS, Nsight Compute CSV, and 10 Hz NVML receipts into structured JSON."""

import csv
import hashlib
import json
import os
import re
import sys


def parse_ptxas_file(path):
    """Extract per-kernel register, stack, spill, barrier, and static smem properties from ptxas -v."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    kernels = {}
    cur = None
    compile_re = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
    spill_re = re.compile(
        r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
    )
    reg_re = re.compile(r"Used\s+(\d+)\s+registers(?:,\s*used\s+(\d+)\s+barriers)?(?:,\s*(\d+)\s+bytes smem)?")

    for line in lines:
        m = compile_re.search(line)
        if m:
            cur = m.group(1)
            kernels[cur] = {
                "arch": m.group(2),
                "stack_frame_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
                "registers": 0,
                "barriers": 0,
                "static_smem_bytes": 0,
            }
            continue
        if cur is None:
            continue
        ms = spill_re.search(line)
        if ms:
            kernels[cur]["stack_frame_bytes"] = int(ms.group(1))
            kernels[cur]["spill_stores_bytes"] = int(ms.group(2))
            kernels[cur]["spill_loads_bytes"] = int(ms.group(3))
            continue
        mr = reg_re.search(line)
        if mr:
            kernels[cur]["registers"] = int(mr.group(1))
            kernels[cur]["barriers"] = int(mr.group(2)) if mr.group(2) else 0
            kernels[cur]["static_smem_bytes"] = int(mr.group(3)) if mr.group(3) else 0
    return kernels


def parse_sass_file(path):
    """Extract per-kernel SASS instruction counts, spill checks, SHFL/SEL/LDG128/E2M1/F2FP ops."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    kernels = {}
    cur = None
    cur_lines = []
    header_re = re.compile(r"^\s*Function\s*:\s*(\S+)")
    inst_re = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_.]+)")

    def flush():
        if cur is None:
            return
        counts = {}
        total_insts = 0
        spills_ldl = 0
        spills_stl = 0
        shfl_ops = 0
        sel_ops = 0
        ldg128_ops = 0
        ffma_ops = 0
        dfma_ops = 0
        f2fp_ops = 0
        e2m1_ops = 0
        snippet = []
        e2m1_lines = []
        for line in cur_lines:
            m = inst_re.match(line)
            if not m:
                continue
            op = m.group(1)
            if op == "NOP":
                continue
            total_insts += 1
            base = op.split(".")[0]
            counts[op] = counts.get(op, 0) + 1
            if base == "LDL":
                spills_ldl += 1
            elif base == "STL":
                spills_stl += 1
            elif base == "SHFL" or base.startswith("SHFL"):
                shfl_ops += 1
            elif base == "SEL":
                sel_ops += 1
            elif base == "FFMA":
                ffma_ops += 1
            elif base == "DFMA":
                dfma_ops += 1
            if op == "LDG.E.128" or op.startswith("LDG.E.128."):
                ldg128_ops += 1
            if "F2FP" in op or "FP2F" in op:
                f2fp_ops += 1
            if "E2M1" in op or "E2M1" in line:
                e2m1_ops += 1
                if len(e2m1_lines) < 12:
                    e2m1_lines.append(line.strip())
            if len(snippet) < 28:
                snippet.append(line.strip())

        top_ops = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        kernels[cur] = {
            "total_instructions": total_insts,
            "local_load_spills_LDL": spills_ldl,
            "local_store_spills_STL": spills_stl,
            "SHFL_ops": shfl_ops,
            "SEL_ops": sel_ops,
            "LDG128_ops": ldg128_ops,
            "FFMA_ops": ffma_ops,
            "DFMA_ops": dfma_ops,
            "F2FP_ops": f2fp_ops,
            "E2M1_ops": e2m1_ops,
            "top_opcodes": dict(top_ops),
            "e2m1_witness_lines": e2m1_lines,
            "sass_snippet": snippet,
        }

    for line in text.splitlines():
        hm = header_re.match(line)
        if hm:
            flush()
            cur = hm.group(1)
            cur_lines = []
        elif cur is not None:
            cur_lines.append(line)
    flush()
    return kernels


def scrub_and_parse_ncu_csv(path):
    """Scrub Host Name & Process Name paths in-place, then parse ncu --csv --page raw."""
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith('"ID"') or line.startswith("ID,"):
            header_idx = i
            break
    if header_idx is None:
        return []

    raw_rows = list(csv.reader(lines[header_idx:]))
    if len(raw_rows) < 3:
        return []
    headers = raw_rows[0]
    units = raw_rows[1]

    host_col = headers.index("Host Name") if "Host Name" in headers else None
    proc_col = headers.index("Process Name") if "Process Name" in headers else None

    cleaned_rows = [headers, units]
    for row in raw_rows[2:]:
        if host_col is not None and host_col < len(row):
            row[host_col] = "<redacted-host>"
        if proc_col is not None and proc_col < len(row):
            row[proc_col] = os.path.basename(row[proc_col]) if row[proc_col] else ""
        cleaned_rows.append(row)

    # Rewrite CSV cleanly without hostnames or absolute local paths
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        for r in cleaned_rows:
            writer.writerow(r)

    meta_cols = {
        "ID",
        "Process ID",
        "Process Name",
        "Host Name",
        "Kernel Name",
        "Context",
        "Stream",
        "Block Size",
        "Grid Size",
        "Device",
        "CC",
    }
    keep_metrics = {
        "gpu__time_duration.sum",
        "launch__registers_per_thread",
        "launch__registers_per_thread_allocated",
        "launch__shared_mem_per_block_static",
        "launch__shared_mem_per_block_dynamic",
        "launch__occupancy_limit_registers",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "sm__inst_executed.sum",
        "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
        "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
        "smsp__sass_inst_executed_op_shared_ld.sum",
        "smsp__sass_inst_executed_op_shared_st.sum",
        "dram__bytes.sum",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    }
    results = []
    for row in cleaned_rows[2:]:
        if len(row) < 5 or not row[0].strip() or row[0].strip() == "ID":
            continue
        entry = {"launch_id": "", "kernel_name": "", "block_size": "", "grid_size": "", "metrics": {}}
        for col_i, h in enumerate(headers):
            val = row[col_i] if col_i < len(row) else ""
            unit = units[col_i] if col_i < len(units) else ""
            if h == "ID":
                entry["launch_id"] = val
            elif h == "Kernel Name":
                entry["kernel_name"] = val
            elif h == "Block Size":
                entry["block_size"] = val
            elif h == "Grid Size":
                entry["grid_size"] = val
            elif h not in meta_cols and h in keep_metrics:
                clean_val = val.replace(",", "").strip()
                try:
                    num_val = float(clean_val)
                except ValueError:
                    num_val = clean_val
                entry["metrics"][h] = {"value": num_val, "unit": unit}
        results.append(entry)
    return results


def load_json_if_exists(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_energy_and_gates_summary(out_dir):
    nvml = load_json_if_exists(os.path.join(out_dir, "nvml_summary.json")) or {}
    bench = load_json_if_exists(os.path.join(out_dir, "fused_bench.json")) or {}
    phases = nvml.get("phases", {})
    overall = nvml.get("overall", {})
    records = bench.get("records", [])

    # First pass: compute per-record energy telemetry
    enriched = []
    by_key = {}
    for rec in records:
        pinfo = phases.get(rec["phase"], {})
        avg_w = float(pinfo.get("nvml_avg_power_w", 0.0))
        if avg_w <= 0.0:
            avg_w = float(overall.get("nvml_avg_power_w", 0.0))
        lat_ms = float(rec["latency_ms"])
        batch_b = int(rec["B"])
        j_call = avg_w * (lat_ms * 1e-3)
        j_tok = j_call / float(batch_b)
        tok_per_j = (1.0 / j_tok) if j_tok > 0.0 else 0.0
        eff_gb = float(rec["effective_bytes"]) / 1e9
        j_per_gb = (j_call / eff_gb) if eff_gb > 0.0 else 0.0

        row = dict(rec)
        row["nvml_samples"] = int(pinfo.get("samples", 0))
        row["nvml_avg_power_w"] = round(avg_w, 4)
        row["nvml_peak_power_w"] = float(pinfo.get("nvml_peak_power_w", 0.0))
        row["energy_j_per_tok"] = round(j_tok, 9)
        row["energy_tok_per_j"] = round(tok_per_j, 4)
        row["energy_j_per_gb"] = round(j_per_gb, 6)
        row["energy_wh_phase"] = float(pinfo.get("energy_wh_run", 0.0))
        enriched.append(row)
        by_key[(rec["shape"], batch_b, rec["arm"])] = row

    # Second pass: compute speedups and ratios vs Arm 0 (cuBLAS BF16) and Arm 1 (Plain NVFP4)
    for row in enriched:
        bf16 = by_key.get((row["shape"], row["B"], "arm0_cublas_bf16"))
        plain = by_key.get((row["shape"], row["B"], "arm1_plain_nvfp4"))
        if bf16 and row["latency_ms"] > 0.0:
            row["speedup_vs_cublas_bf16"] = round(bf16["latency_ms"] / row["latency_ms"], 4)
        else:
            row["speedup_vs_cublas_bf16"] = 0.0
        if bf16 and bf16["energy_j_per_tok"] > 0.0:
            row["energy_ratio_vs_cublas_bf16"] = round(
                row["energy_j_per_tok"] / bf16["energy_j_per_tok"], 4
            )
        else:
            row["energy_ratio_vs_cublas_bf16"] = 0.0
        if plain and plain["latency_ms"] > 0.0:
            row["latency_ratio_vs_plain_nvfp4"] = round(row["latency_ms"] / plain["latency_ms"], 4)
        else:
            row["latency_ratio_vs_plain_nvfp4"] = 0.0

    # Criterion 1: Joint1b x 4/6 Dual-Projection beats cuBLAS BF16 by >= 2.0x latency AND <= 0.55x J/tok
    # on B=1 decode across 4096x14336, 14336x4096, 8192x8192, and 151936x4096.
    c1_shapes = ["4096x14336", "14336x4096", "8192x8192", "151936x4096"]
    c1_details = {}
    c1_pass = True
    for sh in c1_shapes:
        r = by_key.get((sh, 1, "arm3_joint1b46_dualproj"))
        ok = (
            r is not None
            and r["speedup_vs_cublas_bf16"] >= 2.0
            and r["energy_ratio_vs_cublas_bf16"] <= 0.55
        )
        c1_details[sh] = {
            "speedup_vs_cublas_bf16": r["speedup_vs_cublas_bf16"] if r else 0.0,
            "energy_ratio_vs_cublas_bf16": r["energy_ratio_vs_cublas_bf16"] if r else 0.0,
            "pass": ok,
        }
        if not ok:
            c1_pass = False

    # Criterion 2: Joint1b x 4/6 stays within <= 1.30x latency of Plain NVFP4 GEMV (B=1 all 5 shapes)
    all_shapes = ["4096x4096", "4096x14336", "14336x4096", "8192x8192", "151936x4096"]
    c2_details = {}
    c2_pass = True
    for sh in all_shapes:
        r = by_key.get((sh, 1, "arm3_joint1b46_dualproj"))
        ok = r is not None and r["latency_ratio_vs_plain_nvfp4"] <= 1.30
        c2_details[sh] = {
            "latency_ratio_vs_plain_nvfp4": r["latency_ratio_vs_plain_nvfp4"] if r else 0.0,
            "theoretical_bw_ratio": round(5.5625 / 4.5, 4),
            "pass": ok,
        }
        if not ok:
            c2_pass = False

    # Criterion 3: Fused LM-Head + TubeGuard Top-2 epilogue adds <= 3% over bare Arm 3 LM-Head
    # and beats cuBLAS BF16 LM-Head by >= 2.0x latency and <= 0.55x J/tok at B=1.
    r3_lm = by_key.get(("151936x4096", 1, "arm3_joint1b46_dualproj"))
    r4_lm = by_key.get(("151936x4096", 1, "arm4_lmhead_tubeguard"))
    epilogue_ovh_pct = (
        round(((r4_lm["latency_ms"] / r3_lm["latency_ms"]) - 1.0) * 100.0, 4)
        if (r3_lm and r4_lm and r3_lm["latency_ms"] > 0.0)
        else 999.0
    )
    c3_pass = (
        r4_lm is not None
        and r3_lm is not None
        and epilogue_ovh_pct <= 3.0
        and r4_lm["speedup_vs_cublas_bf16"] >= 2.0
        and r4_lm["energy_ratio_vs_cublas_bf16"] <= 0.55
    )
    c3_details = {
        "epilogue_overhead_pct_vs_bare_arm3": epilogue_ovh_pct,
        "speedup_vs_cublas_bf16": r4_lm["speedup_vs_cublas_bf16"] if r4_lm else 0.0,
        "energy_ratio_vs_cublas_bf16": r4_lm["energy_ratio_vs_cublas_bf16"] if r4_lm else 0.0,
        "pass": c3_pass,
    }

    # Measured effective TubeGuard hybrid decode cost (p_esc in {0.10, 0.0974}) vs 1.00 x cuBLAS BF16
    hybrid_models = {}
    for label, p_esc in (("tubeguard_10pct", 0.10), ("tubeguard_9p74pct", 0.0974)):
        per_shape = {}
        for sh in all_shapes:
            bf = by_key.get((sh, 1, "arm0_cublas_bf16"))
            j_arm = "arm4_lmhead_tubeguard" if sh == "151936x4096" else "arm3_joint1b46_dualproj"
            j1 = by_key.get((sh, 1, j_arm))
            if bf and j1:
                t_hyb = (1.0 - p_esc) * j1["latency_ms"] + p_esc * bf["latency_ms"]
                e_hyb = (1.0 - p_esc) * j1["energy_j_per_tok"] + p_esc * bf["energy_j_per_tok"]
                per_shape[sh] = {
                    "bf16_latency_ms": round(bf["latency_ms"], 6),
                    "joint1b46_latency_ms": round(j1["latency_ms"], 6),
                    "hybrid_latency_ms": round(t_hyb, 6),
                    "hybrid_speedup_vs_bf16": round(bf["latency_ms"] / t_hyb, 4),
                    "bf16_j_per_tok": bf["energy_j_per_tok"],
                    "joint1b46_j_per_tok": j1["energy_j_per_tok"],
                    "hybrid_j_per_tok": round(e_hyb, 9),
                    "hybrid_tok_per_j": round(1.0 / e_hyb, 4) if e_hyb > 0.0 else 0.0,
                    "hybrid_energy_ratio_vs_bf16": round(e_hyb / bf["energy_j_per_tok"], 4)
                    if bf["energy_j_per_tok"] > 0.0
                    else 0.0,
                }

        # Aggregate 32-layer 8B-class decode proxy (linear projections + 151936x4096 LM-Head):
        # 32 layers x (4 x 4096x4096 attn + 2 x 14336x4096 MLP up/gate + 1 x 4096x14336 MLP down) + 1 LM-Head
        weights_32l = [
            ("4096x4096", 32 * 4),
            ("14336x4096", 32 * 2),
            ("4096x14336", 32 * 1),
            ("151936x4096", 1),
        ]
        tot_bf_ms = 0.0
        tot_j1_ms = 0.0
        tot_bf_j = 0.0
        tot_j1_j = 0.0
        valid_agg = True
        for sh, mult in weights_32l:
            ps = per_shape.get(sh)
            if not ps:
                valid_agg = False
                break
            tot_bf_ms += mult * ps["bf16_latency_ms"]
            tot_j1_ms += mult * ps["joint1b46_latency_ms"]
            tot_bf_j += mult * ps["bf16_j_per_tok"]
            tot_j1_j += mult * ps["joint1b46_j_per_tok"]
        agg_32l = {}
        if valid_agg and tot_bf_ms > 0.0 and tot_bf_j > 0.0:
            t_hyb_32 = (1.0 - p_esc) * tot_j1_ms + p_esc * tot_bf_ms
            e_hyb_32 = (1.0 - p_esc) * tot_j1_j + p_esc * tot_bf_j
            agg_32l = {
                "bf16_step_ms": round(tot_bf_ms, 4),
                "joint1b46_step_ms": round(tot_j1_ms, 4),
                "hybrid_step_ms": round(t_hyb_32, 4),
                "bf16_tok_per_s": round(1000.0 / tot_bf_ms, 2),
                "joint1b46_tok_per_s": round(1000.0 / tot_j1_ms, 2),
                "hybrid_tok_per_s": round(1000.0 / t_hyb_32, 2),
                "joint1b46_speedup_vs_bf16": round(tot_bf_ms / tot_j1_ms, 4),
                "hybrid_speedup_vs_bf16": round(tot_bf_ms / t_hyb_32, 4),
                "bf16_step_j_per_tok": round(tot_bf_j, 6),
                "joint1b46_step_j_per_tok": round(tot_j1_j, 6),
                "hybrid_step_j_per_tok": round(e_hyb_32, 6),
                "bf16_step_tok_per_j": round(1.0 / tot_bf_j, 4),
                "joint1b46_step_tok_per_j": round(1.0 / tot_j1_j, 4),
                "hybrid_step_tok_per_j": round(1.0 / e_hyb_32, 4),
                "joint1b46_energy_ratio_vs_bf16": round(tot_j1_j / tot_bf_j, 4),
                "hybrid_energy_ratio_vs_bf16": round(e_hyb_32 / tot_bf_j, 4),
            }
        hybrid_models[label] = {
            "escalation_rate": p_esc,
            "per_shape_b1": per_shape,
            "aggregate_32layer_8b_plus_lmhead_b1": agg_32l,
        }

    return {
        "gpu_name": nvml.get("gpu_name", "unknown"),
        "power_limit_w": nvml.get("power_limit_w"),
        "overall_nvml": overall,
        "pretransform_x_dual_us": bench.get("pretransform_x_dual_us", []),
        "records": enriched,
        "evaluation_criteria": {
            "criterion_1_vs_cublas_bf16": {"pass": c1_pass, "shapes": c1_details},
            "criterion_2_vs_plain_nvfp4": {"pass": c2_pass, "shapes": c2_details},
            "criterion_3_lmhead_tubeguard": c3_details,
            "all_criteria_pass": bool(c1_pass and c2_pass and c3_pass),
        },
        "tubeguard_hybrid_decode_cost": hybrid_models,
        "energy_disclaimer": nvml.get(
            "energy_disclaimer",
            "Board-level GPU power sampled at ~10 Hz via NVML reflects total board rail draw "
            "including idle/static leakage, VRAM/GDDR7 rails, PCIe/fan/VRM losses, ambient "
            "thermal drift, and sensor averaging latency, not isolated on-die or Landauer energy.",
        ),
    }


def write_sha256sums(out_dir):
    files = []
    for root, _, filenames in os.walk(out_dir):
        for fn in filenames:
            if fn == "SHA256SUMS":
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, out_dir)
            files.append((rel, full))
    files.sort()
    lines = []
    for rel, full in files:
        h = hashlib.sha256()
        with open(full, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {rel}")
    with open(os.path.join(out_dir, "SHA256SUMS"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines)


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: parse_telemetry.py <out_dir>\n")
        sys.exit(1)
    out_dir = sys.argv[1]

    ptxas_summary = parse_ptxas_file(
        os.path.join(out_dir, "ptxas_fused_joint1b46_gemv_bench.txt")
    )
    with open(os.path.join(out_dir, "ptxas_summary.json"), "w", encoding="utf-8") as f:
        json.dump(ptxas_summary, f, indent=2)

    sass_summary = parse_sass_file(
        os.path.join(out_dir, "sass_fused_joint1b46_gemv_bench.txt")
    )
    with open(os.path.join(out_dir, "sass_summary.json"), "w", encoding="utf-8") as f:
        json.dump(sass_summary, f, indent=2)

    ncu_summary = {
        "fused_gemv_raw": scrub_and_parse_ncu_csv(os.path.join(out_dir, "ncu_fused_raw.csv")),
    }
    with open(os.path.join(out_dir, "ncu_summary.json"), "w", encoding="utf-8") as f:
        json.dump(ncu_summary, f, indent=2)

    energy_gates = build_energy_and_gates_summary(out_dir)
    with open(os.path.join(out_dir, "energy_and_gates_summary.json"), "w", encoding="utf-8") as f:
        json.dump(energy_gates, f, indent=2)

    witness_lines = ["=== fused_joint1b46_gemv_bench ==="]
    for kname, info in sorted(sass_summary.items()):
        witness_lines.append(
            f"Kernel: {kname} | insts={info['total_instructions']} "
            f"LDL={info['local_load_spills_LDL']} STL={info['local_store_spills_STL']} "
            f"SHFL={info['SHFL_ops']} SEL={info['SEL_ops']} LDG128={info['LDG128_ops']} "
            f"F2FP={info['F2FP_ops']} E2M1={info['E2M1_ops']} FFMA={info['FFMA_ops']}"
        )
        for wl in info["e2m1_witness_lines"][:6]:
            witness_lines.append(f"  [E2M1] {wl}")
    with open(os.path.join(out_dir, "sass_witnesses.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(witness_lines) + "\n")

    # Remove bulky multi-MB raw SASS dump after parsing
    raw_sass = os.path.join(out_dir, "sass_fused_joint1b46_gemv_bench.txt")
    if os.path.exists(raw_sass):
        os.remove(raw_sass)

    n_hashed = write_sha256sums(out_dir)
    c_pass = energy_gates["evaluation_criteria"]["all_criteria_pass"]
    print(f"PARSE_TELEMETRY_OK=1 files_hashed={n_hashed} all_criteria_pass={c_pass}")


if __name__ == "__main__":
    main()
