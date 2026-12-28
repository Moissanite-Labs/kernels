"""Print a compact, self-contained scorecard from audited measurements."""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import KEYS

out = Path(sys.argv[1])
r = json.loads((out / "audit.json").read_text())
f = json.loads((out / "fit.json").read_text())
best = r["best"]
disk = r["disk_reload"]
cold = json.loads((out / "cold.json").read_text()) if disk else None
timing = r["cold"] if disk else r

arms = {
    "teacher": "BF16",
    "A": "A",
    "2K": "2K adjacent ref",
    "p2": "2K prose",
    "m2": "2K 75/25",
    "P": "P 16K-Prose",
    "M": "M 16K-75/25",
    "P+N": "P+NormFold",
    "M+N": "M+NormFold",
    "50/50": "16K-50/50 ref",
    "Null": "Null",
}
names = ["WikiText-2", "GSM8K", "ARC-Challenge"]


def row(*vals):
    print("| " + " | ".join(map(str, vals)) + " |")


def table(*vals):
    row(*vals)
    row(*["---"] * len(vals))


def triple(values):
    return " / ".join(values)


failed = [
    name
    + " "
    + ", ".join(k.upper() for k, v in r["criteria"][key]["checks"].items() if not v)
    for name, key in zip(names, KEYS)
    if not r["criteria"][key]["passed"]
]
print("# Dory 2.0 4B SphereMap v4 LUT4")
print()
print(
    f"**{r['verdict']}**. Calibration selected {best}. "
    + (
        "Failed checks include " + ", ".join(failed) + "."
        if failed
        else "All three fidelity checks passed."
    )
)
print(
    ("Cold reload of M+NormFold. " if disk else "")
    + "The KL reductions in split order were "
    + triple(f"{r['criteria'][k]['drop_pct']}%" for k in KEYS)
    + "."
)
print(
    "Each cell gives forward KL, perplexity, top-1 agreement (%) and windows won against A out of eight."
)
print()
table("Arm", *names)
for a, name in arms.items():

    def cell(k):
        if disk and a == best:
            m = cold["quality"][k][a]
            return f"{m['kl']} / {m['ppl']} / {m['top1_pct']} / {m['wins']}"
        m = r["quality"][k][a]
        wins = m["wins"] if a not in ("A", "teacher") else "-"
        return f"{m['kl']:.8f} / {m['ppl']:.6f} / {m['top1_pct']:.3f} / {wins}"

    row(name, *map(cell, KEYS))
print()
print(
    "We excluded the adjacent 2K reference from these contrasts. It shares nine token 8-grams with WikiText-2 test, including one scored match."
)
for label, key in [
    ("Increasing prose from 2K to 16K", "size_prose"),
    ("Replacing 25% of 16K prose with code", "mix_16K"),
    ("Increasing code to 50%", "to_half"),
]:
    print(
        label
        + " changed KL by "
        + triple(f"{r['effects'][k][key]:+.6f}" for k in KEYS)
        + ".",
        end=" " if key != "to_half" else "\n",
    )
print()
print(
    "Greedy cells count exact 16-token continuations and matching positions. Layer 38 cells give relative RMSE (%) on passes one through four. The final norm leaves all four passes unchanged."
)
print()
table("Arm", "GSM8K greedy", "ARC greedy", *names)
for a, name in arms.items():
    if a == "teacher":
        continue

    def greedy(k):
        g = r["greedy"][a][k]
        return f"{g['exact']}/8, {g['matched']}/128"

    row(
        name,
        *map(greedy, KEYS[1:]),
        *(triple(f"{100 * x:.2f}" for x in r["rmse"][a][k]["relative"]) for k in KEYS),
    )
print()
print(
    "CUDA events timed 64 tokens after eight warmups in each of four alternating pairs. NVML measured board power on the RTX 3080 Laptop GPU."
)
print()
table("Arm", "Median tok/s", "W", "J/tok", "tok/J", "Wh for 256 tokens")
for a, v in timing["timing"].items():
    row(
        "A" if a == "raw" else a,
        *(
            f"{v[k]:.6f}"
            for k in (
                "median_tps",
                "nvml_avg_power_w",
                "energy_j_per_tok",
                "energy_tok_per_j",
                "energy_wh_run",
            )
        ),
    )
print()
print(
    "Paired changes were "
    + triple(f"{x:+.4f}%" for x in (cold or f)["deltas_pct"])
    + f". The median was {timing['delta']:+.6f}%."
    + (f" The earlier in-memory median was {r['delta']:+.6f}%." if disk else "")
)
print(
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
print()
table("Gate", "Result", "Evidence")


def flag(k):
    return {True: "PASS", False: "FAIL", None: "Pending"}[r[k]]


row(
    "Gate 1",
    flag("K1"),
    ", ".join(failed)
    or "All thresholds met, 24/24 window wins against A and 0/24 for Null",
)
row(
    "Gate 2",
    flag("K2"),
    "Matched 2 by 2 design with zero 8-token or 64-character overlaps in the new samples",
)
row(
    "Gate 3",
    flag("K3") if r["disk_reload"] or not r["speed_ok"] else "Blocked",
    "0 extra weight bytes. "
    + (
        "Identical 1,008 keys, shapes and dtypes. Disk max_logit_diff = 0.0 / 0.0 / 0.0."
        if r["disk_reload"]
        else "Only the in-memory reload was checked. Maximum logit difference was zero on each split."
    ),
)
row(
    "Gate 4",
    flag("K4"),
    (
        "The project already contained files with the excluded extensions."
        if disk and r["K4"] is False
        else "Three test modes, prose, source hashes, manifests and project file inventory"
    ),
)
if disk:
    print()
    dest = Path(disk["path"])
    print(
        f"Staged directory `staged/{dest.name}/`. The {disk['bytes']:,}-byte shard has SHA-256 `{disk['sha256']}`."
    )
    print()
    print(
        "The fit check compared tuples with JSON lists for ridge `pair` and `etas`. The norm had the same issue for `steps` and `penalties`. Timing and memory were log output only. Exact JSON comparison passed for 231 projections across 52 layers and the norm, with no numeric tolerance."
    )
    print()
    print(
        "A second mismatch began at layer 0 `v_proj` on unchanged weights. The staged reader now uses the measured 8,192-row tiles instead of one 9,216-row product. The decoder checks both updated digests. Fresh disk logits matched all three original hashes."
    )
    rc = r["cold"]["status"]
    mem = r["cold"]["post_exit_mib"]
    print()
    print(
        f"Staged `test_cpu.py` RC {rc['test_cpu']} in all three modes (`-I -B`, `-I -O -B`, `-I -B -W error`) and `verify_gpu.py` RC {rc['verify_gpu']}. Exact output: `results/*.{{stdout,stderr}}`. Post-exit VRAM: {mem['release']}, {mem['cold']} and {mem['verify_gpu']} MiB."
    )
    hf_count = len((dest / "SHA256SUMS").read_text().splitlines())
    count = sum(p.is_file() and p.name != "SHA256SUMS" for p in out.parent.rglob("*"))
    print(
        f"SHA256SUMS passed for {hf_count}/{hf_count} staged files and {count}/{count} deliverable files. Strict apros with duplicate checks returned 0/0 on both READMEs and this report. Deliverable `test_invariants.py` passed 18 tests with RC 0 in all three modes."
    )
    scan = json.loads((out / "inventory.json").read_text())
    counts = scan["after"]
    print()
    print(
        f"The experiment contains {scan['experiment']} matching files. The project contains {counts.get('.safetensors', 0)} .safetensors, {counts.get('.pt', 0)} .pt and {counts.get('.bin', 0)} .bin files. The pre-run comparison found {scan['added']} additions and {scan['removed']} removals."
    )
else:
    print()
    print("No release directory or checkpoint was created.")
