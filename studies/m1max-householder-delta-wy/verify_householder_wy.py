#!/usr/bin/env python3
"""
Offline pure-stdlib verifier for HouseholderDelta (C = 32 FP32 WY) cross-silicon parity.
Zero bare asserts, zero external dependencies, 3-mode Python -I parity safe.
"""
import csv
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def fail(msg: str) -> None:
    sys.stderr.write(f"FAIL: {msg}\n")
    raise SystemExit(1)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def hex_to_f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def hex_list_to_f32le_bytes(hlist) -> bytes:
    return b"".join(struct.pack("<I", int(h, 16)) for h in hlist)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_fp64_algebraic_identity(vec: dict) -> tuple[float, float, float, float]:
    """Independently compute BOTH token-by-token FP64 and chunk-C=32 WY FP64 from hex inputs."""
    C = int(vec["C"])
    Dk = int(vec["Dk"])
    Dv = int(vec["Dv"])
    Q = [float(hex_to_f32(h)) for h in vec["Q_hex"]]
    K = [float(hex_to_f32(h)) for h in vec["K_hex"]]
    V = [float(hex_to_f32(h)) for h in vec["V_hex"]]
    S0 = [float(hex_to_f32(h)) for h in vec["S0_hex"]]
    g = [float(hex_to_f32(h)) for h in vec["g_hex"]]
    beta = [float(hex_to_f32(h)) for h in vec["beta_hex"]]

    # 1. Token-by-token exact FP64 recurrence
    S = list(S0)
    O_seq = [0.0] * (C * Dv)
    for t in range(C):
        alpha = math.exp(g[t])
        b = beta[t]
        S = [x * alpha for x in S]
        kt = K[t * Dk : (t + 1) * Dk]
        vt = V[t * Dv : (t + 1) * Dv]
        qt = Q[t * Dk : (t + 1) * Dk]
        e = [0.0] * Dv
        for j in range(Dv):
            dot = 0.0
            for r in range(Dk):
                dot += kt[r] * S[r * Dv + j]
            e[j] = b * (vt[j] - dot)
        for r in range(Dk):
            kr = kt[r]
            base = r * Dv
            for j in range(Dv):
                S[base + j] += kr * e[j]
        for j in range(Dv):
            acc = 0.0
            for r in range(Dk):
                acc += qt[r] * S[r * Dv + j]
            O_seq[t * Dv + j] = acc

    # 2. Chunk-C=32 WY exact FP64
    G = []
    acc_g = 0.0
    for t in range(C):
        acc_g += g[t]
        G.append(acc_g)
    expG = [math.exp(x) for x in G]
    Gamma = [[math.exp(G[i] - G[j]) if i >= j else 0.0 for j in range(C)] for i in range(C)]

    # GK = K @ K^T
    GK = [[sum(K[i * Dk + r] * K[j * Dk + r] for r in range(Dk)) for j in range(C)] for i in range(C)]
    L = [[beta[i] * Gamma[i][j] * GK[i][j] if i > j else 0.0 for j in range(C)] for i in range(C)]
    T = [[0.0] * C for _ in range(C)]
    for j in range(C):
        T[j][j] = beta[j]
        for i in range(j + 1, C):
            T[i][j] = -sum(L[i][p] * T[p][j] for p in range(j, i))

    Wc = [[sum(T[i][p] * expG[p] * K[p * Dk + d] for p in range(i + 1)) for d in range(Dk)] for i in range(C)]
    Uc = [[sum(T[i][p] * V[p * Dv + d] for p in range(i + 1)) for d in range(Dv)] for i in range(C)]

    Unew = [
        [Uc[i][j] - sum(Wc[i][r] * S0[r * Dv + j] for r in range(Dk)) for j in range(Dv)]
        for i in range(C)
    ]
    S_wy = [0.0] * (Dk * Dv)
    exp_last_m = [math.exp(G[C - 1] - G[t]) for t in range(C)]
    for r in range(Dk):
        for j in range(Dv):
            ds = sum(exp_last_m[t] * K[t * Dk + r] * Unew[t][j] for t in range(C))
            S_wy[r * Dv + j] = expG[C - 1] * S0[r * Dv + j] + ds

    QKt = [[sum(Q[i * Dk + r] * K[j * Dk + r] for r in range(Dk)) for j in range(C)] for i in range(C)]
    Mc = [[QKt[i][j] * Gamma[i][j] if i >= j else 0.0 for j in range(C)] for i in range(C)]
    O_wy = [0.0] * (C * Dv)
    for i in range(C):
        for j in range(Dv):
            qs = sum(expG[i] * Q[i * Dk + r] * S0[r * Dv + j] for r in range(Dk))
            lo = sum(Mc[i][p] * Unew[p][j] for p in range(i + 1))
            O_wy[i * Dv + j] = qs + lo

    alg_err_S = max(abs(S[i] - S_wy[i]) for i in range(Dk * Dv))
    alg_err_O = max(abs(O_seq[i] - O_wy[i]) for i in range(C * Dv))

    # Compare exported FP32 hex Snext & Oc against FP64 ground truth
    S32 = [float(hex_to_f32(h)) for h in vec["Snext_hex"]]
    O32 = [float(hex_to_f32(h)) for h in vec["Oc_hex"]]
    fp32_err_S = max(abs(S[i] - S32[i]) for i in range(Dk * Dv))
    fp32_err_O = max(abs(O_seq[i] - O32[i]) for i in range(C * Dv))
    return alg_err_S, alg_err_O, fp32_err_S, fp32_err_O


def main() -> int:
    # 1. Verify deterministic JSON vectors & FP64 algebraic identity
    vec_path = DATA / "householder_wy_sm86_vectors.json"
    check(vec_path.exists(), f"Missing {vec_path}")
    vdoc = json.loads(vec_path.read_text(encoding="utf-8"))
    check(vdoc.get("chunk_size") == 32, "Expected chunk_size == 32")
    vecs = vdoc.get("vectors", [])
    check(len(vecs) == 6, f"Expected 6 regimes, got {len(vecs)}")

    full_hex_checked = 0
    for v in vecs:
        reg = v["regime"]
        check(v["amx_vs_fmaf_Snext_bit_diffs"] == 0, f"{reg}: AMX Snext bit_diffs != 0")
        check(v["amx_vs_fmaf_Oc_bit_diffs"] == 0, f"{reg}: AMX Oc bit_diffs != 0")
        check(v["metal_sharedexp_vs_fmaf_Snext_bit_diffs"] == 0, f"{reg}: Metal Snext bit_diffs != 0")
        check(v["metal_sharedexp_vs_fmaf_Oc_bit_diffs"] == 0, f"{reg}: Metal Oc bit_diffs != 0")
        check(v["sha256_f32le"]["Snext_fmaf"] == v["sha256_f32le"]["Snext_amx"], f"{reg}: Snext SHA mismatch")
        check(v["sha256_f32le"]["Snext_fmaf"] == v["sha256_f32le"]["Snext_metal"], f"{reg}: Snext Metal SHA mismatch")
        check(v["sha256_f32le"]["Oc_fmaf"] == v["sha256_f32le"]["Oc_amx"], f"{reg}: Oc SHA mismatch")
        check(v["sha256_f32le"]["Oc_fmaf"] == v["sha256_f32le"]["Oc_metal"], f"{reg}: Oc Metal SHA mismatch")
        if v.get("has_full_hex"):
            full_hex_checked += 1
            for tkey, skey in [("T_hex", "T"), ("Wc_hex", "Wc"), ("Uc_hex", "Uc"),
                               ("Unew_hex", "Unew"), ("Snext_hex", "Snext_fmaf"), ("Oc_hex", "Oc_fmaf")]:
                got_sha = hashlib.sha256(hex_list_to_f32le_bytes(v[tkey])).hexdigest()
                check(got_sha == v["sha256_f32le"][skey], f"{reg}: {tkey} SHA256 mismatch")
            alg_s, alg_o, f32_s, f32_o = verify_fp64_algebraic_identity(v)
            check(alg_s < 1e-13 and alg_o < 1e-13,
                  f"{reg}: FP64 WY vs sequential identity error too high: S={alg_s:.2e}, O={alg_o:.2e}")
            check(abs(f32_s - float(v["fp64_max_abs_err_Snext"])) < 1e-10,
                  f"{reg}: Snext FP64 error mismatch: recomputed={f32_s:.3e} vs logged={v['fp64_max_abs_err_Snext']}")
            check(abs(f32_o - float(v["fp64_max_abs_err_Oc"])) < 1e-10,
                  f"{reg}: Oc FP64 error mismatch: recomputed={f32_o:.3e} vs logged={v['fp64_max_abs_err_Oc']}")
    check(full_hex_checked == 2, f"Expected 2 full-hex vectors, got {full_hex_checked}")

    # 2. Verify parity CSV (6/6 regimes bit-exact across CPU fmaf, P-AMX A!=B, and Metal Stage 2)
    with (DATA / "householder_wy_parity.csv").open("r", newline="", encoding="utf-8") as fp:
        par_rows = list(csv.DictReader(fp))
    check(len(par_rows) == 96, f"Expected 96 parity rows (6x15 + 2x3 SSYRK alias rows), got {len(par_rows)}")
    for stage_name, expected_n in [
        ("amx_vs_fmaf", 36),
        ("metal_stage2_from_fmaf_vs_fmaf", 18),
        ("hetero_metal_sharedexp_vs_fmaf", 18),
    ]:
        rows = [r for r in par_rows if r["stage_cmp"] == stage_name]
        check(len(rows) == expected_n, f"Expected {expected_n} rows for {stage_name}, got {len(rows)}")
        for r in rows:
            check(int(r["bit_diffs"]) == 0 and int(r["max_ulp"]) == 0,
                  f"{stage_name} parity failed on {r['regime']} {r['tensor']}: bd={r['bit_diffs']} ulp={r['max_ulp']}")
    alias_rows = [r for r in par_rows if r["stage_cmp"] == "amx_ssyrk_alias_trap_vs_fmaf"]
    check(len(alias_rows) == 6, f"Expected 6 SSYRK alias trap rows, got {len(alias_rows)}")
    for r in alias_rows:
        check(int(r["bit_diffs"]) > 0, f"Expected non-zero SSYRK alias trap diffs on {r['regime']} {r['tensor']}")

    # 3. Verify DAZ/FTZ decay-gate audit CSV
    with (DATA / "householder_daz_ftz_audit.csv").open("r", newline="", encoding="utf-8") as fp:
        daz_rows = list(csv.DictReader(fp))
    check(len(daz_rows) == 110, f"Expected 110 DAZ/FTZ rows, got {len(daz_rows)}")
    for r in daz_rows:
        # P-AMX FPCR.FZ=0 must match CPU fmaf() 0 bit diffs across ALL 110 rows!
        check(int(r["amx_vs_fmaf_bit_diffs"]) == 0,
              f"AMX vs fmaf diverged at {r['sweep_mode']} g={r['g_param']}: bd={r['amx_vs_fmaf_bit_diffs']}")
        g_val = float(r["g_param"])
        # Safe clamp floor G31 >= -60.0 must have 0 bit diffs across all modes & state scales!
        if r["sweep_mode"] != "uniform_per_token_g" and g_val >= -60.0:
            check(int(r["metal_sharedexp_S_bit_diffs"]) == 0 and int(r["metal_sharedexp_O_bit_diffs"]) == 0,
                  f"Safe floor G>=-60 violated at {r['sweep_mode']} g={g_val}")
    # Confirm smoking-gun DAZ erasure on 1e6 state at g=-88
    daz88 = [r for r in daz_rows if r["sweep_mode"] == "chunk_G_large_1e6_daz_trap" and abs(float(r["g_param"]) + 88.0) < 1e-6]
    check(len(daz88) == 1 and int(daz88[0]["metal_sharedexp_S_zero_flushes"]) == 2048,
          "Expected 2048/2048 DAZ zero-flushes at g=-88 on 1e6 large state")

    # 3b. P_CTW prose-to-CSV consistency check: README DAZ/FTZ table exp(G_31) hex must match CSV verbatim
    csv_exp_hex = {
        float(r["G31"]): r["exp_G31_hex"].lower()
        for r in daz_rows
        if r["sweep_mode"] == "chunk_G_unit_state_v0"
    }
    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    daz_table_hits = re.findall(r"^\|\s*`(-?[0-9]+(?:\.[0-9]+)?)`\s*\|\s*`(0x[0-9a-fA-F]{8})`\s*\|", readme_txt, flags=re.M)
    check(len(daz_table_hits) == 9, f"Expected 9 DAZ/FTZ table rows in README.md, got {len(daz_table_hits)}")
    checked_g_vals = set()
    for g_str, hex_str in daz_table_hits:
        g_val = float(g_str)
        check(g_val in csv_exp_hex, f"README DAZ row G_31={g_str} not found in CSV")
        check(hex_str.lower() == csv_exp_hex[g_val],
              f"README exp(G_31) hex mismatch at G_31={g_str}: README={hex_str} vs CSV={csv_exp_hex[g_val]}")
        checked_g_vals.add(g_val)
    check(-60.0 in checked_g_vals and -65.0 in checked_g_vals,
          "README DAZ/FTZ table missing -60.0 or -65.0 rows")

    # 4. Verify V020 Performance, 1:1 Braiding, DRAM Reconciliation & GPUPH P6 lock CSV
    with (DATA / "householder_wy_perf_v020.csv").open("r", newline="", encoding="utf-8") as fp:
        perf_rows = list(csv.DictReader(fp))
    check(len(perf_rows) == 10, f"Expected 10 perf rows (2 configs x 5 modes), got {len(perf_rows)}")
    by_cm = {(r["config"], r["mode"]): r for r in perf_rows}
    for r in perf_rows:
        wall_s = float(r["wall_ms"]) / 1e3
        mode = r["mode"]
        if mode.startswith("stage1_"):
            mb = float(r["ior_cpu_dcs_rd_mb"]) + float(r["ior_cpu_dcs_wr_mb"])
        elif mode == "stage2_metal_p6_solo":
            mb = float(r["ior_gfx_dcs_rd_mb"]) + float(r["ior_gfx_dcs_wr_mb"])
        else:
            mb = float(r["ior_tot_dcs_mb"])
        recomputed_gb_s = mb / (wall_s * 1e3)
        logged_gb_s = float(r["eff_dram_gb_s"])
        check(abs(recomputed_gb_s - logged_gb_s) <= 0.05,
              f"{r['config']} {mode}: DRAM reconciliation failed ({recomputed_gb_s:.2f} vs {logged_gb_s:.2f})")

    for cfg in ("dory_64x32_hv96_T4096", "gen_128x128_hv32_T4096"):
        for m in ("stage2_metal_p6_solo", "concurrent_hw_noninterference_p6"):
            r = by_cm[(cfg, m)]
            check(int(r["ior_gpuph_p6_locked"]) == 1, f"{cfg} {m}: GPUPH P6 not locked!")
            check(float(r["ior_gpuph_weighted_mhz"]) >= 1285.0, f"{cfg} {m}: GPU MHz < 1285")
        t_mtl = float(by_cm[(cfg, "stage2_metal_p6_solo")]["wall_ms"])
        t_ni = float(by_cm[(cfg, "concurrent_hw_noninterference_p6")]["wall_ms"])
        check(t_ni <= t_mtl * 1.05, f"{cfg}: non-interference wall {t_ni:.2f}ms exceeded 1.05x solo Metal {t_mtl:.2f}ms")

        r_b = by_cm[(cfg, "braided_1to1_8pamx_metal")]
        s1_chk = int(r_b["stage1_chunks"])
        s2_chk = int(r_b["stage2_chunks"])
        n_chk = int(r_b["n_chunks"])
        n_it = int(r_b["iters"])
        check(s1_chk == s2_chk and s1_chk == n_chk * n_it,
              f"{cfg}: braided_1to1 work mismatch s1={s1_chk} s2={s2_chk} expected={n_chk * n_it}")
        # Check causal 1:1 overlap speedup against serial 8P Stage 1 + Metal Stage 2 for the same chunk count
        us_s1 = float(by_cm[(cfg, "stage1_8p_amx_solo")]["us_per_chunk"])
        us_s2 = float(by_cm[(cfg, "stage2_metal_p6_solo")]["us_per_chunk"])
        us_br = float(r_b["us_per_chunk"])
        check(us_br < (us_s1 + us_s2),
              f"{cfg}: braided 1:1 {us_br:.3f} us/chk not faster than serial {us_s1 + us_s2:.3f} us/chk")

    r_128_br = by_cm[("gen_128x128_hv32_T4096", "braided_1to1_8pamx_metal")]
    check(int(r_128_br["ior_gpuph_p6_locked"]) == 1 and float(r_128_br["ior_gpuph_weighted_mhz"]) >= 1290.0,
          "gen_128x128 braided_1to1_8pamx_metal lost GPUPH P6 lock!")

    # 5. Verify SHA256SUMS if present
    sums_path = ROOT / "SHA256SUMS"
    if sums_path.exists():
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        check(len(lines) >= 6, f"Too few SHA256SUMS entries: {len(lines)}")
        for ln in lines:
            parts = ln.split()
            check(len(parts) == 2, f"Malformed SHA256SUMS line: {ln}")
            digest, rel = parts
            target = ROOT / rel
            check(target.exists(), f"Missing file in SHA256SUMS: {rel}")
            got = sha256_file(target)
            check(got == digest, f"SHA256 mismatch for {rel}: expected {digest}, got {got}")

    # 6. Hygiene check: zero host-home path leaks in source/scripts/data/README
    bad_mac = "/" + "Users" + "/"
    bad_lin = "/" + "home" + "/"
    for p in list((ROOT / "src").glob("*")) + list(DATA.glob("*")) + [ROOT / "verify_householder_wy.py", ROOT / "r4.sh", ROOT / "README.md"]:
        if p.exists() and p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            check(bad_mac not in txt and bad_lin not in txt, f"Host path leak in {p.name}")

    print("PASS: HouseholderDelta C=32 FP32 WY verification complete (6/6 regimes 0-bit-diff across CPU/AMX/Metal, 2/2 FP64 identities < 1e-13, 110/110 AMX DAZ 0-bit-diff, 1:1 braided overlap + DRAM reconciliation + GPUPH P6 locked, SHA256SUMS OK, 0 leaks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
