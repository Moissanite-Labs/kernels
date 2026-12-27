"""Check replay identity, coverage, margins, controls and traffic accounting."""
import ast
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

MODELS = {"0.5B": (336, 64, 7), "1.5B": (336, 128, 6), "3B": (576, 128, 8)}
LENGTHS = (4096, 8192, 16384, 32768)
EPS = (.01, .005, .001)
KEY = ["case", "model", "T"]
PARAMS = ["hd", "bits", "mode", "width", "bound", "eps"]


def check(condition, name):
    if not condition:
        raise ValueError(name)


def replay_check():
    torch.set_num_threads(1)
    inputs = json.loads(Path("hqk_inputs.json").read_text())
    prior = json.loads(Path("geometry.json").read_text())["qkv_sha256"]
    check(len(inputs) == 12, "input count")
    max_q = 0
    for model, t in itertools.product(MODELS, LENGTHS):
        path = Path("../replays") / f"Qwen2.5-{model}-{t}.pt"
        with path.open("rb") as f:
            check(inputs[path.name] == hashlib.file_digest(f, "sha256").hexdigest(), path)
        replay = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        digest = hashlib.sha256()
        for triple in replay:
            max_q = max(max_q, triple[0].double().norm(dim=-1).max().item())
            if path.stem in prior:
                for tensor in triple:
                    digest.update(tensor.contiguous().view(torch.uint8).numpy())
        if path.stem in prior:
            check(digest.hexdigest() == prior[path.stem], "geometry inputs")
    check(max_q < 256, "guard query cap")
    return max_q


def validation(x, ref):
    cases = {("real", model, t) for model in MODELS for t in LENGTHS}
    cases.update((kind, model, 8192) for kind in ("gaussian", "needle") for model in MODELS)
    check(len(ref) == len(cases) and set(ref.groupby(KEY).groups) == cases, "reference coverage")
    check(set(x.groupby(KEY).groups) == cases, "sweep coverage")
    check(np.isfinite(x.select_dtypes(include="number")).all().all(), "nonfinite")
    check(np.isfinite(ref.select_dtypes(include="number")).all().all(), "reference nonfinite")
    for (kind, model, t), group in x.groupby(KEY):
        heads, d, g = MODELS[model]
        if kind != "real":
            heads = 8*g
        expected = set(itertools.product([0, 1], [2, 3, 4], ["symmetric", "affine"],
                                         {64, d}, ["CS", "Holder", "sub8"], EPS))
        check(len(group) == len(expected) and set(group[PARAMS].itertuples(index=False, name=None))
              == expected, "parameters")
        check(((group.heads == heads) & (group.d == d) & (group.blocks == heads*t//16)
               & (group.kv_blocks == heads*t//(16*g))).all(), "shapes")
    for col in ("min_peak", "min_upper", "min_lower", "min_relative_z_margin"):
        check(x[col].min() >= 0, col)
    check(((x.max_removed_over_kept <= x.max_certificate) & (x.max_certificate <= x.eps)
           & (x.violations == 0) & (x.shared_pct <= x.pruned_pct)
           & (x.shared_pct >= 0) & (x.drops <= x.blocks - x.heads*9)).all(), "budget")
    check(np.allclose(x.pruned_pct, 100*x.drops/x.blocks)
          and np.allclose(x.shared_pct, 100*x.shared_drops/x.kv_blocks), "percentages")
    check(x.sort_values("eps").groupby(KEY+PARAMS[:-1]).drops.diff().dropna().min() >= 0, "nested")
    check((x[x.case == "needle"].needle_hits == x[x.case == "needle"].heads).all(), "recall")
    gaussian = x[x.case == "gaussian"]
    check((gaussian.max_removed_over_kept <= gaussian.eps).all(), "Gaussian false drops")
    check(ref.max_rotation_error.max() < 1e-7, "orthogonality")
    baseline_check(ref)


def gaussian_quota():
    # Independent impossibility check for dropping a Gaussian block with the
    # fused policy. Even exact block mass must fit this per-block allowance.
    minimum = np.inf
    blocks = 0
    for _, d, g in MODELS.values():
        for i in range(8):
            rng = np.random.default_rng(913+i)
            q, k = rng.standard_normal((g, d)), rng.standard_normal((8192, d))
            mass = np.exp(q @ k.T / np.sqrt(d)).reshape(g, -1, 16).sum(2)
            witness = mass[:, 0] + mass[:, -8:].sum(1)
            quota = .01*witness/(mass.shape[1]-9)
            minimum = min(minimum, (mass[:, 1:-8].min(1)/quota).min())
            blocks += mass.size
    check(minimum > 1, "null quota")
    return dict(gaussian_quota_min_cost_ratio=minimum, gaussian_quota_blocks=blocks,
                gaussian_quota_drops=0)


def gpu_audit():
    raw = json.loads(Path("hqk_timing.json").read_text())
    table = pd.read_csv("hqk_timing.csv").set_index(["model", "T", "mode"])
    cases = set(itertools.product(("1.5B", "3B"), (16384, 32768)))
    check(len(raw) == 4 and {(r["model"], r["T"]) for r in raw} == cases, "GPU cases")
    check(len(table) == 16, "timing rows")
    counts = hits = 0
    for row in raw:
        check(set(row["arms"]) == {"flash", "dense", "hqk", "sorted"}
              and row["backend"] == "FLASH_ATTENTION", "arms")
        model, t = row["model"], row["T"]
        heads, _, g = MODELS[model]
        check(row["layers"]*row["heads"] == heads, "GPU heads")
        for mode, arm in row["arms"].items():
            record = table.loc[(model, t, mode)]
            checks = arm["audit"]
            n = row["layers"] if mode in ("hqk", "sorted") else 0
            check(len(checks) == n, "GPU layers")
            for a in checks:
                check(a["blocks"] == row["heads"]*t//16 and a["violations"] == 0
                      and min(a["min_upper"], a["min_cost"], a["min_witness"]) >= 0
                      and 0 <= a["max_ratio"] <= a["max_certificate"] <= .01, "GPU checks")
                counts += a["blocks"]
                hits += a["violations"]
            check(np.isclose(record.pruned_pct, sum(a["drops"] for a in checks)*1600/(heads*t))
                  and np.isclose(record.shared_pct, sum(a["shared_drops"] for a in checks)*1600*g/(heads*t)),
                  "GPU pruning")
            data = np.array(arm["nvml_samples_s_w"])
            dt = arm["seconds"]
            stamps = data[:, 0]
            check(stamps[0] <= 0 and stamps[-1] >= dt and np.all(np.diff(stamps) > 0), "NVML")
            points = np.r_[0, stamps[(stamps > 0) & (stamps < dt)], dt]
            watts = np.interp(points, stamps, data[:, 1])
            energy = np.trapezoid(watts, points)
            check(np.isclose(record.watts, energy/dt, rtol=1e-5)
                  and np.isclose(record.mJ, 1000*energy/arm["steps"], rtol=1e-5)
                  and np.isclose(record.ms, 1000*dt/arm["steps"]), "power integration")
    z = table.reset_index()
    z = z[z["mode"].isin(["sorted", "hqk"])].copy()
    z["metadata_bits_per_dim"] = 32*21/128
    for name, pct in [("head", z.pruned_pct), ("shared", z.shared_pct)]:
        z["b_star_"+name] = 32*pct/100 - z.metadata_bits_per_dim
        z["traffic_over_dense_"+name] = 1 + (4-z["b_star_"+name])/32
    z.to_csv("hqk_gpu_bandwidth.csv", index=False)
    return dict(gpu_peak_checks=counts, gpu_violations=hits)


def baseline_check(ref):
    ids = ["model", "T"]
    geometry = pd.read_csv("hqk_baselines.csv").set_index(ids).sort_index()
    replay = ref[ref.case == "real"].set_index(ids).sort_index()
    check(len(geometry) == 12, "geometry coverage")
    for metric in ("peak_drops", "mass_drops", "heads", "blocks"):
        check((geometry[metric] == replay[metric]).all(), metric)
    prior = pd.read_csv("heads.csv").query("layout == 'time' and B == 16")
    for method in ("ball", "box", "half", "peak", "mass"):
        counts = prior.groupby(ids)[method+"_h0"].sum()
        check((geometry.loc[counts.index, method+"_drops"] == counts).all(), method+" counts")
        if method in ("ball", "box", "half"):
            slack = prior.groupby(ids)[method+"_slack"].mean()
            check(np.allclose(geometry.loc[slack.index, method+"_slack"], slack), method+" slack")


def traffic(real):
    # Ideal packing and one fetch per KV stream. Results exclude alignment and indices.
    z = real[(real.eps == .01) & (real["T"] == 32768)].copy()
    groups = z.d // z.width
    scalars = groups*(1+(z["mode"] == "affine").astype(int))
    scalars += np.where(z.bound == "sub8", z.d//8, 1)
    z["metadata_bits_per_dim"] = 64*scalars/z.d
    for scope, pct in [("head", z.pruned_pct), ("shared", z.shared_pct)]:
        z["b_star_"+scope] = 32*pct/100 - z.metadata_bits_per_dim
        z["traffic_over_dense_"+scope] = 1 + (z.bits-z["b_star_"+scope])/32
    z[["model"]+PARAMS+["slack", "pruned_pct", "shared_pct", "metadata_bits_per_dim",
                         "b_star_head", "b_star_shared", "traffic_over_dense_head",
                         "traffic_over_dense_shared"]].to_csv("hqk_bandwidth.csv", index=False)


def main():
    x, ref = pd.read_csv("hqk.csv"), pd.read_csv("hqk_reference.csv")
    validation(x, ref)
    real = x[x.case == "real"]
    traffic(real)
    gate = real[(real.model == "3B") & (real["T"] == 32768) & (real.eps == .01)]
    one = real[real.eps == .01]
    needles, nulls = x[x.case == "needle"], x[x.case == "gaussian"]
    result = dict(max_real_q_norm=replay_check(), real_replays=12,
                  distinct_real_queries=int(ref[ref.case == "real"].heads.sum()),
                  real_token_intervals=int(one.blocks.sum()*16),
                  real_peak_checks=int(one.blocks.sum()), real_budget_checks=int(real.heads.sum()),
                  real_violations=int(real.violations.sum()),
                  max_real_rotation_error=ref[ref.case == "real"].max_rotation_error.max(),
                  min_upper=real.min_upper.min(), min_lower=real.min_lower.min(),
                  min_relative_z_margin=real.min_relative_z_margin.min(),
                  needle_queries=int(ref[ref.case == "needle"].heads.sum()),
                  needle_hits=int(needles.needle_hits.sum()), needle_tests=int(needles.heads.sum()),
                  gaussian_blocks=int(nulls.blocks.sum()), gaussian_drops=int(nulls.drops.sum()),
                  max_gate_pct=gate.pruned_pct.max(), max_rotated_gate_pct=gate[gate.hd == 1].pruned_pct.max(),
                  gate_cleared=bool(gate.pruned_pct.max() >= 30))
    result["gaussian_budget_violations"] = int(nulls.violations.sum())
    result.update(gaussian_quota())
    result.update(gpu_audit())
    for p in Path(".").rglob("*.py"):
        check(not any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(p.read_text()))), p)
    check(not list(Path(".").rglob("__pycache__")), "bytecode")
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    Path("hqk_audit.json").write_text(report+"\n")


if __name__ == "__main__":
    main()
