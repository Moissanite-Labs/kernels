#!/usr/bin/env python3
"""Parse cuobjdump SASS dumps, Nsight Compute (ncu) CSV, NVML summary, and differential sign binaries."""

import csv
import glob
import hashlib
import json
import os
import re
import sys


def parse_sass_file(path):
    """Extract per-kernel SASS instruction counts, register/spill indicators, and concise snippets."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", errors="replace") as f:
        text = f.read()

    kernels = {}
    cur = None
    cur_lines = []
    header_re = re.compile(r"^\s*Function\s*:\s*(\S+)")
    # Instruction line: /*0010*/   FFMA R4, R2, R3, R4 ;  or  /*0010*/   @P0 BRA 0x40 ;
    inst_re = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_.]+)")

    def flush():
        if cur is None:
            return
        counts = {}
        total_insts = 0
        spills_ldl = 0
        spills_stl = 0
        shfl_ops = 0
        hmma_ops = 0
        qmma_ops = 0
        ffma_ops = 0
        dfma_ops = 0
        fmul_ops = 0
        fadd_ops = 0
        dmul_ops = 0
        dadd_ops = 0
        mufu_ops = 0
        fp4_cvt_ops = 0
        snippet = []
        for line in cur_lines:
            m = inst_re.match(line)
            if not m:
                continue
            op = m.group(1)
            if op in ("NOP",):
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
            elif base in ("HMMA", "HFMA2", "HADD2", "HMUL2"):
                hmma_ops += 1
            elif base in ("QMMA", "OMMA", "IMMA"):
                qmma_ops += 1
            elif base == "FFMA":
                ffma_ops += 1
            elif base == "DFMA":
                dfma_ops += 1
            elif base == "FMUL":
                fmul_ops += 1
            elif base == "FADD":
                fadd_ops += 1
            elif base == "DMUL":
                dmul_ops += 1
            elif base == "DADD":
                dadd_ops += 1
            elif base == "MUFU":
                mufu_ops += 1
            if "F2FP" in op or "FP2F" in op or "E2M1" in line or "FP4" in op or "F2F" in op:
                fp4_cvt_ops += 1
            if len(snippet) < 40:
                snippet.append(line.strip())

        top_ops = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        kernels[cur] = {
            "total_instructions": total_insts,
            "local_load_spills_LDL": spills_ldl,
            "local_store_spills_STL": spills_stl,
            "SHFL_ops": shfl_ops,
            "HMMA_half_ops": hmma_ops,
            "QMMA_OMMA_ops": qmma_ops,
            "FFMA_ops": ffma_ops,
            "DFMA_ops": dfma_ops,
            "FMUL_ops": fmul_ops,
            "FADD_ops": fadd_ops,
            "DMUL_ops": dmul_ops,
            "DADD_ops": dadd_ops,
            "MUFU_ops": mufu_ops,
            "F2FP_cvt_ops": fp4_cvt_ops,
            "top_opcodes": dict(top_ops),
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
    """Parse ncu --csv output (both vertical details format and --page raw horizontal format)."""
    if not os.path.exists(path):
        return []
    with open(path, "r", errors="replace") as f:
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

    # Case 1: Vertical details format ("Metric Name", "Metric Value")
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

    # Case 2: Horizontal --page raw format (row 0 = names, row 1 = units, rows 2+ = data)
    if len(reader) < 3:
        return []
    units = reader[1]
    meta_cols = {"ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Context", "Stream", "Block Size", "Grid Size", "Device", "CC"}
    results = []
    for row in reader[2:]:
        if len(row) < 5 or not row[0].strip():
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


def compare_sign_files(out_dir):
    """Compute exact pairwise sign divergence matrix across exact i128, CPU IEEE no-FMA, and GPU modes."""
    files = {
        "exact_i128": os.path.join(out_dir, "signs_exact_i128.bin"),
        "cpu_ieee_nofma": os.path.join(out_dir, "signs_cpu_ieee_nofma.bin"),
        "gpu_strict_nofma_O0": os.path.join(out_dir, "signs_strict_nofma.bin"),
        "gpu_default_fma_O3": os.path.join(out_dir, "signs_default_fma.bin"),
        "gpu_fastmath_O3": os.path.join(out_dir, "signs_fastmath.bin"),
    }
    data = {}
    for name, path in files.items():
        if os.path.exists(path):
            raw = open(path, "rb").read()
            # signed bytes
            data[name] = [b - 256 if b >= 128 else b for b in raw]

    slices = [
        ("schur_fp32", 0, 2000),
        ("schur_fp64", 2000, 4000),
        ("kuramoto_fp32", 4000, 5500),
        ("orbital_fp32", 5500, 7000),
        ("fwht16_uncentered_fp32", 7000, 10000),
        ("dot_margin_fp32", 10000, 12000),
    ]

    pairs = [
        ("cpu_ieee_nofma", "gpu_strict_nofma_O0"),
        ("gpu_strict_nofma_O0", "gpu_default_fma_O3"),
        ("gpu_default_fma_O3", "gpu_fastmath_O3"),
        ("gpu_strict_nofma_O0", "gpu_fastmath_O3"),
        ("exact_i128", "cpu_ieee_nofma"),
        ("exact_i128", "gpu_strict_nofma_O0"),
        ("exact_i128", "gpu_default_fma_O3"),
        ("exact_i128", "gpu_fastmath_O3"),
    ]

    matrix = {}
    for a, b in pairs:
        if a not in data or b not in data or len(data[a]) != len(data[b]):
            continue
        va, vb = data[a], data[b]
        total_diff = 0
        total_opp = 0
        per_fam = {}
        for fname, lo, hi in slices:
            diffs = 0
            opps = 0
            for i in range(lo, hi):
                if va[i] != vb[i]:
                    diffs += 1
                    if va[i] != 0 and vb[i] == -va[i]:
                        opps += 1
            total_diff += diffs
            total_opp += opps
            per_fam[fname] = {"n": hi - lo, "sign_mismatches": diffs, "opposite_sign_flips": opps}
        matrix[f"{a}__vs__{b}"] = {
            "total_cases": len(va),
            "total_sign_mismatches": total_diff,
            "total_opposite_sign_flips": total_opp,
            "by_family": per_fam,
        }
    return matrix


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."

    sass_summary = {}
    for spath in sorted(glob.glob(os.path.join(out_dir, "sass_*.txt"))):
        base = os.path.basename(spath)
        sass_summary[base] = parse_sass_file(spath)

    with open(os.path.join(out_dir, "sass_summary.json"), "w") as f:
        json.dump(sass_summary, f, indent=2)

    ncu_raw = parse_ncu_csv(os.path.join(out_dir, "ncu_raw.csv"))
    ncu_det = parse_ncu_csv(os.path.join(out_dir, "ncu_details.csv"))
    with open(os.path.join(out_dir, "ncu_summary.json"), "w") as f:
        json.dump({"raw_metrics": ncu_raw, "basic_details": ncu_det}, f, indent=2)
    ncu_parsed = ncu_raw if ncu_raw else ncu_det

    # Combine NVML + bench_results for exact energy_j_per_tok & energy_tok_per_j
    nvml_path = os.path.join(out_dir, "nvml_summary.json")
    bench_path = os.path.join(out_dir, "bench_results.json")
    if os.path.exists(nvml_path) and os.path.exists(bench_path):
        nvml = json.load(open(nvml_path))
        bench = json.load(open(bench_path))
        tokens_M = bench.get("quant_shape", {}).get("tokens_M", 8192)
        gemm_flops = bench.get("gemm_shape", {}).get("flops", 0.0)
        energy_table = {}
        for kname, kdata in bench.get("kernels", {}).items():
            ph = nvml.get("phases", {}).get(kname, {})
            avg_p = ph.get("nvml_avg_power_w", nvml.get("overall", {}).get("nvml_avg_power_w", 0.0))
            ms = kdata.get("ms", 0.0)
            s_per_call = ms * 1e-3
            j_per_call = avg_p * s_per_call
            entry = {
                "ms_per_call": ms,
                "nvml_avg_power_w": avg_p,
                "nvml_samples": ph.get("samples", 0),
                "energy_j_per_call": round(j_per_call, 8),
                "energy_wh_phase": ph.get("energy_wh_run", 0.0),
            }
            if kname.startswith("quant_"):
                j_per_tok = j_per_call / max(tokens_M, 1)
                tok_per_j = (tokens_M / j_per_call) if j_per_call > 0 else 0.0
                entry["energy_j_per_tok"] = round(j_per_tok, 10)
                entry["energy_tok_per_j"] = round(tok_per_j, 4)
            else:
                j_per_gflop = (j_per_call / (gemm_flops * 1e-9)) if gemm_flops > 0 else 0.0
                entry["energy_j_per_gflop"] = round(j_per_gflop, 10)
                entry["energy_gflop_per_j"] = round(1.0 / j_per_gflop, 4) if j_per_gflop > 0 else 0.0
            energy_table[kname] = entry
        if "quant_plain" in energy_table and energy_table["quant_plain"]["energy_j_per_tok"] > 0:
            base_j = energy_table["quant_plain"]["energy_j_per_tok"]
            for kname, entry in energy_table.items():
                if kname.startswith("quant_"):
                    entry["energy_tax_pct"] = round(100.0 * (entry["energy_j_per_tok"] - base_j) / base_j, 4)
        with open(os.path.join(out_dir, "energy_per_kernel.json"), "w") as f:
            json.dump(
                {
                    "nvml_overall": nvml.get("overall", {}),
                    "energy_disclaimer": nvml.get("energy_disclaimer", ""),
                    "kernels": energy_table,
                },
                f,
                indent=2,
            )

    pairwise = compare_sign_files(out_dir)
    with open(os.path.join(out_dir, "diff_pairwise_matrix.json"), "w") as f:
        json.dump(pairwise, f, indent=2)

    # Write SHA256SUMS for all result JSON/CSV/TXT artifacts
    sums = []
    for fname in sorted(os.listdir(out_dir)):
        fpath = os.path.join(out_dir, fname)
        if os.path.isfile(fpath) and fname != "SHA256SUMS":
            h = hashlib.sha256(open(fpath, "rb").read()).hexdigest()
            sums.append(f"{h}  {fname}")
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")

    print(f"PARSE_PASS=1 sass_files={len(sass_summary)} ncu_kernels={len(ncu_parsed)} pairwise_pairs={len(pairwise)}")


if __name__ == "__main__":
    main()
