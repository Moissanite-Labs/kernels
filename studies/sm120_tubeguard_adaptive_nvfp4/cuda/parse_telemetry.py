#!/usr/bin/env python3
"""Parse cuobjdump SASS dumps, Nsight Compute (ncu) CSVs, and 10 Hz NVML telemetry into receipts."""

import csv
import hashlib
import json
import os
import re
import sys


def parse_sass_file(path):
    """Extract per-kernel SASS instruction counts, spill checks, and native E2M1/SHFL witnesses."""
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
        ffma_ops = 0
        f2fp_ops = 0
        e2m1_ops = 0
        vote_ops = 0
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
            elif base == "SHFL":
                shfl_ops += 1
            elif base == "FFMA":
                ffma_ops += 1
            elif base == "VOTE":
                vote_ops += 1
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
            "VOTE_ops": vote_ops,
            "FFMA_ops": ffma_ops,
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


def parse_ncu_csv(path):
    """Parse ncu --csv output (supports both --page raw horizontal and vertical details formats)."""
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

    reader = list(csv.reader(lines[header_idx:]))
    if not reader:
        return []
    headers = reader[0]

    if "Metric Name" in headers and "Metric Value" in headers:
        h_idx = {h: idx for idx, h in enumerate(headers)}
        by_launch = {}
        for row in reader[1:]:
            if len(row) <= h_idx["Metric Value"]:
                continue
            lid = row[h_idx["ID"]] if "ID" in h_idx else "0"
            kname = row[h_idx["Kernel Name"]] if "Kernel Name" in h_idx else "unknown"
            mname = row[h_idx["Metric Name"]]
            mval = row[h_idx["Metric Value"]]
            munit = row[h_idx["Metric Unit"]] if "Metric Unit" in h_idx else ""
            key = (lid, kname)
            if key not in by_launch:
                by_launch[key] = {
                    "launch_id": lid,
                    "kernel_name": kname,
                    "block_size": row[h_idx["Block Size"]] if "Block Size" in h_idx else "",
                    "grid_size": row[h_idx["Grid Size"]] if "Grid Size" in h_idx else "",
                    "metrics": {},
                }
            if mname:
                clean_val = mval.replace(",", "").strip()
                try:
                    num_val = float(clean_val)
                except ValueError:
                    num_val = clean_val
                by_launch[key]["metrics"][mname] = {"value": num_val, "unit": munit}
        return list(by_launch.values())

    if len(reader) < 3:
        return []
    units = reader[1]
    meta_cols = {
        "ID", "Process ID", "Process Name", "Host Name", "Kernel Name",
        "Context", "Stream", "Block Size", "Grid Size", "Device", "CC",
    }
    results = []
    for row in reader[2:]:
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
            elif h not in meta_cols and h.strip():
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


def build_energy_summary(out_dir):
    nvml = load_json_if_exists(os.path.join(out_dir, "nvml_summary.json")) or {}
    tg_bench = load_json_if_exists(os.path.join(out_dir, "tubeguard_bench.json")) or {}
    ad_bench = load_json_if_exists(os.path.join(out_dir, "adaptive_bench.json")) or {}
    phases = nvml.get("phases", {})

    tg_energy = []
    for row in tg_bench.get("sustained_nvml_phases", []):
        pinfo = phases.get(row["phase"], {})
        avg_w = float(pinfo.get("nvml_avg_power_w", 0.0))
        us_tok = float(row["us_per_token"])
        uj_tok = avg_w * us_tok  # W * us = uJ
        j_tok = uj_tok * 1e-6
        tok_per_j = (1.0 / j_tok) if j_tok > 0.0 else 0.0
        tg_energy.append({
            "phase": row["phase"],
            "dtype": row["dtype"],
            "kernel": row["kernel"],
            "V": row["V"],
            "B": row["B"],
            "us_per_call": row["us_per_call"],
            "us_per_token": us_tok,
            "eff_gbps": row["eff_gbps"],
            "nvml_samples": int(pinfo.get("samples", 0)),
            "nvml_avg_power_w": round(avg_w, 4),
            "nvml_peak_power_w": float(pinfo.get("nvml_peak_power_w", 0.0)),
            "energy_uj_per_tok": round(uj_tok, 6),
            "energy_j_per_tok": round(j_tok, 10),
            "energy_tok_per_j": round(tok_per_j, 2),
        })

    ad_energy = []
    plain_j_gb = None
    for row in ad_bench.get("benchmarks", []):
        pinfo = phases.get(row["phase"], {})
        avg_w = float(pinfo.get("nvml_avg_power_w", 0.0))
        ms_call = float(row["ms_per_call"])
        j_call = avg_w * (ms_call * 1e-3)
        gb_call = float(row["bytes_moved"]) / 1e9
        j_per_gb = (j_call / gb_call) if gb_call > 0.0 else 0.0
        m_tokens = float(ad_bench.get("shape", {}).get("M", 8192))
        uj_tok = (j_call * 1e6) / m_tokens if m_tokens > 0.0 else 0.0
        if row["kernel"] == "plain_nvfp4" and plain_j_gb is None:
            plain_j_gb = j_per_gb
        e_ovh = ((j_per_gb / plain_j_gb) - 1.0) * 100.0 if (plain_j_gb and plain_j_gb > 0.0) else 0.0
        ad_energy.append({
            "phase": row["phase"],
            "kernel": row["kernel"],
            "regime": row["regime"],
            "ms_per_call": ms_call,
            "eff_gbps": row["eff_gbps"],
            "overhead_vs_plain_pct": row["overhead_vs_plain_pct"],
            "nvml_samples": int(pinfo.get("samples", 0)),
            "nvml_avg_power_w": round(avg_w, 4),
            "nvml_peak_power_w": float(pinfo.get("nvml_peak_power_w", 0.0)),
            "energy_j_per_gb": round(j_per_gb, 6),
            "energy_uj_per_tok": round(uj_tok, 6),
            "energy_overhead_vs_plain_pct": round(e_ovh, 3),
        })

    return {
        "gpu_name": nvml.get("gpu_name", "unknown"),
        "power_limit_w": nvml.get("power_limit_w"),
        "overall_nvml": nvml.get("overall", {}),
        "tubeguard_energy": tg_energy,
        "adaptive_nvfp4_energy": ad_energy,
        "energy_disclaimer": nvml.get(
            "energy_disclaimer",
            "Board-level GPU power sampled at ~10 Hz via NVML reflects total board rail draw including idle/VRAM/PCIe/VRM losses, not isolated on-die or Landauer energy.",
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

    sass_summary = {
        "tubeguard_top2_bench": parse_sass_file(os.path.join(out_dir, "sass_tubeguard_top2_bench.txt")),
        "adaptive_mcfwht_nvfp4_bench": parse_sass_file(os.path.join(out_dir, "sass_adaptive_mcfwht_nvfp4_bench.txt")),
        "siliquant_nvfp4_mcfwht_sm120": parse_sass_file(os.path.join(out_dir, "siliquant_out", "kernel.sass")),
    }
    with open(os.path.join(out_dir, "sass_summary.json"), "w", encoding="utf-8") as f:
        json.dump(sass_summary, f, indent=2)

    ncu_summary = {
        "tubeguard_raw": parse_ncu_csv(os.path.join(out_dir, "ncu_tubeguard_raw.csv")),
        "adaptive_raw": parse_ncu_csv(os.path.join(out_dir, "ncu_adaptive_raw.csv")),
        "siliquant_g4": parse_ncu_csv(os.path.join(out_dir, "siliquant_out", "ncu_metrics.csv")),
    }
    with open(os.path.join(out_dir, "ncu_summary.json"), "w", encoding="utf-8") as f:
        json.dump(ncu_summary, f, indent=2)

    energy_summary = build_energy_summary(out_dir)
    with open(os.path.join(out_dir, "energy_summary.json"), "w", encoding="utf-8") as f:
        json.dump(energy_summary, f, indent=2)

    # Also trim bulky full raw sass dumps out of out_dir? Keep compact sass_witnesses.txt + sass_summary.json
    witness_lines = []
    for bin_name, kmap in sass_summary.items():
        witness_lines.append(f"=== {bin_name} ===")
        for kname, info in sorted(kmap.items()):
            witness_lines.append(
                f"Kernel: {kname} | insts={info['total_instructions']} LDL={info['local_load_spills_LDL']} "
                f"STL={info['local_store_spills_STL']} SHFL={info['SHFL_ops']} VOTE={info['VOTE_ops']} "
                f"F2FP={info['F2FP_ops']} E2M1={info['E2M1_ops']}"
            )
            for wl in info["e2m1_witness_lines"][:6]:
                witness_lines.append(f"  [E2M1] {wl}")
    with open(os.path.join(out_dir, "sass_witnesses.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(witness_lines) + "\n")

    n_hashed = write_sha256sums(out_dir)
    print(f"PARSE_TELEMETRY_OK=1 files_hashed={n_hashed}")


if __name__ == "__main__":
    main()
