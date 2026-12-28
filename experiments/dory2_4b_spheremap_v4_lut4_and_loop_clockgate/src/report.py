"""Recompute protocol, quality, energy summaries and publication receipts from local records."""

from pathlib import Path
import os, sys, ast, re, shutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_candidate import read, save, check, digest, windows
from paired import compare

root = Path(os.environ["STAGE"])
base = Path(os.environ["PREVIOUS"])
package = Path.cwd().parent
arms = ["pure_adaptive", "protected_6down", "recurrent_protected", "ranked_multistart"]
labels = dict(
    bf16="BF16",
    v3="v3",
    v4="v4 eager",
    graph="v4 graph",
    pure_adaptive="Adaptive",
    protected_6down="Six down",
    recurrent_protected="Ranked",
    ranked_multistart="Ranked + scale search",
)
status = "UNCONTROLLED_LAPTOP_NOT_CLAIMED"
disclaimer = "Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
scope = "Uncontrolled laptop thermals. The 100 Hz board readings exclude CPU and RAM. " + disclaimer


def collect():
    selection = read("selection.json")
    winner = selection["winner"]
    reference = read(base / "eval_windows.json")["models"]
    protocol = read(base / "eval_protocol.json")
    protocol = {
        k: protocol[k]
        for k in (
            "corpus",
            "join",
            "stride",
            "bos",
            "reset",
            "loops",
            "batch_windows",
            "logit_tile",
            "decode",
        )
    }
    split = read("eval-bf16.json")["token_ids_le_i64_sha256"]
    controls = read("eval-pure_adaptive.json")["token_ids_le_i64_sha256"]
    rank = read("ranking.json")
    gates = read("clock.json")
    flips = read("test-positions.json")["flips"]
    earliest = [next(k + 1 for k, changed in enumerate(row) if not changed) for row in zip(*flips)]
    saved = sum(4 - t for t in earliest)
    # With one permitted error, a position can move to loop one.
    gains = sorted([t - 1 for t in earliest], reverse=True)
    gates["oracle"] = dict(
        exit_counts=[earliest.count(k) for k in range(1, 5)],
        zero_pct=100 * saved / 2048,
        five_pct=100 * (saved + sum(gains[:5])) / 2048,
    )

    protocol.update(
        test_token_ids_le_i64_sha256=split,
        control_token_ids_le_i64_sha256=controls,
        calibration_token_ids_le_i64_sha256=rank["token_ids_le_i64_sha256"],
        clock_calibration_token_ids_le_i64_sha256=gates["validation"]["token_ids_le_i64_sha256"],
        fit="Per physical mixer matrix, sign columns, orthonormal H64, group RMS normalisation, 32768 histogram bins from -8 to +8, up to 256 empirical Lloyd-Max iterations from normal levels, FP16 centroids, three FP16 least-squares scale updates. No text used.",
        ranking="First 128 validation targets. Eight independent batch rows. Replace one physical projection throughout all uses. Descending positive reduction in BF16 KL per added byte with 4096 bytes of header headroom.",
        controls="First 32 test windows for model selection. Prefer lower control KL, then PPL, then higher agreement. Full scores include these positions.",
        clock="First 512 validation positions vs first 512 test positions, fixed four-loop conditioning, including the full output stack. Thresholds fitted only on validation.",
        extra="Ranked pins held fixed, 17 RMS starts in sixteenths from 10 to 26, three refits each, retain the smallest post-rounding group squared error.",
        quality="Full vocabulary KL from BF16. Teacher forcing uses dense BF16 reconstruction. Single-token packed decode uses activation rotation and can round differently.",
        decode_memory="BF16 streams outer feed-forward matrices and outer value, output and gate matrices from host memory. Host embedding lookup prevents capture of the full step.",
        kernel="Four warps per eight output rows. Signed activation butterflies, 256 half pairs, FP16 product, ordered FP32 accumulation. Relative error uses the L2 norm of the entire output vector.",
    )
    quality = {}
    by_window = {}
    for key in ["bf16", "v3", *arms, "v4"]:
        data = read(f"eval-{key}.json")
        rows = windows(data["batches"])
        full = key in ["v4", "bf16", "v3"]
        check(len(rows) == (590 if full else 32), key)
        check(data["token_ids_le_i64_sha256"] == (split if full else controls), "token hash")
        check(data["summary"]["tokens"] == (301616 if full else 16384), "targets")
        by_window[key] = rows
        quality[key] = data["summary"]
    for k, name in [("bf16", "bf16"), ("v3", "protected")]:
        check(by_window[k] == windows(reference[name]), "baseline windows " + k)
    check(by_window[winner] == by_window["v4"][:32], "promoted control")
    stages = {}
    for f in sorted(Path(".").glob("*.nvml.json")):
        name = f.name.split(".")[0]
        row = read(f)
        row["post_exit_mib"] = int(Path(name + ".mib").read_text())
        check(row["cleanup_bytes"] == 0 and row["post_exit_mib"] < 50, "cleanup " + name)
        check(row["nvml_peak_mib"] <= (2048 if name.startswith("quantize") else 5632), "VRAM " + name)
        check(row["unknown_bits"] == 0 and row["energy_power_status"] == status, "telemetry " + name)
        check(row["success"] or name.startswith("aborted-"), "stage " + name)
        stages[name] = row
    check(read("cold.json") == read("anchor.json"), "cold reload")
    decode = read("interleaved.json")
    parity = read("extended.json")
    check(
        all(
            not r["fp32_bit_diffs"] and not r["bf16_bit_diffs"] and r["fp64_relative_l2"] < 1e-5
            for r in parity.values()
        ),
        "kernel",
    )
    for row in decode["runs"].values():
        check(len(row["repeats"]) == 3 and row["same_trajectory"], "trajectory")
    check(decode["graph_token_differences"] == 0, "graph parity")
    receipt = dict(
        energy_power_status=status,
        disclaimer=scope,
        protocol=protocol,
        stages=stages,
        inventory=read("inventory.json"),
        squared_errors=read("scale_search.json"),
        ordered_packing=read("ordered_pack.json"),
        controls=selection,
        quality=quality,
        builds={a: read(f"build-{a}.json") for a in arms},
        ranking=rank,
        decode=decode,
        component_timings_ms=read("components.json"),
        clock=gates,
        parity=parity,
        outside_control=compare(by_window["v3"], by_window["v4"]),
        cold_reload=read("cold.json"),
        anchor_match=True,
    )
    save(root / "eval_protocol.json", protocol)
    save(root / "eval_nvml_receipt.json", receipt)
    save(
        root / "eval_windows.json",
        dict(columns=["targets", "sum_nll", "sum_kl", "top1_matches"], models=by_window),
    )
    save("summary.json", receipt)
    for f in Path(".").glob("*.csv.gz"):
        shutil.copyfile(f, root / f.name)
    return receipt


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *(line(r) for r in rows)]
    )


def tables(r):
    ctl = r["controls"]["control"]
    win = r["controls"]["winner"]

    def triple(q):
        return [f"{q['ppl']:.6f}", f"{q['kl']:.8f}", f"{q['top1_pct']:.5f}"]

    rows = []
    for a in ["bf16", "v3", *arms]:
        full = r["quality"][a if a in ("bf16", "v3") else "v4"] if a in ("bf16", "v3", win) else None
        size = {"bf16": 8232405632, "v3": 2947072704}.get(a)
        rows.append(
            [
                labels[a],
                size or r["builds"][a]["model_bytes"],
                *triple(ctl[a]),
                *(triple(full) if full else ["-"] * 3),
            ]
        )
    q = table(["Arm", "Bytes", "32 PPL", "KL", "Top 1 %", "590 PPL", "KL", "Top 1 %"], rows)
    rows = []
    for key, a in r["decode"]["runs"].items():
        med = a["summary"]
        rows.append(
            [labels[key]]
            + [
                f"{med[k]:.6f}"
                for k in (
                    "tok_s",
                    "nvml_avg_power_w",
                    "energy_j_per_tok",
                    "energy_tok_per_j",
                    "energy_wh_run",
                )
            ]
            + [f"{med[k]:.2f}" for k in ("pytorch_peak_mib", "nvml_peak_mib")]
        )
    rows.append(["Adaptive loops", "Ineligible", "-", "-", "-", "-", "-", "-"])
    speed = table(
        ["Path", "tok/s", "Board W", "J/tok", "tok/J", "Wh/run", "Allocator MiB", "Board MiB"], rows
    )
    t = r["clock"]["test"]
    loop = table(
        ["Loop", "Mean step L2", "Mean ratio", "Agreed / 512", "Top 1 %", "Mean KL"],
        [
            [
                i + 1,
                f"{t['mean_delta'][i]:.5f}",
                f"{t['mean_rho'][i - 1]:.5f}" if i else "-",
                t["stable"][i],
                f"{t['stable'][i] * 100 / 512:.4f}",
                f"{t['mean_kl'][i]:.7f}",
            ]
            for i in range(4)
        ],
    )
    g = r["clock"]["gates"]

    def one(k):
        row = g[k]["held_out"]
        return f"{row['flips']} / {row['kl']:.6g} / {row['avg_loops']:.5f} / {row['saved_pct']:.4f}"

    gates = table(
        ["Rule", "0 flips allowed", "2 allowed", "10 allowed"],
        [["Strict envelope", one("strict"), "-", "-"]]
        + [
            [name, *[one(key + "_" + str(i)) for i in (0, 2, 10)]]
            for key, name in [
                ("clock", "ClockGate"),
                ("margin", "Margin"),
                ("entropy", "Entropy"),
                ("residual", "Residual"),
            ]
        ],
    )
    latency = table(
        [
            "Path (ms)",
            "Projections",
            "Householder",
            "Attention + KV",
            "Head",
            "Other + gaps",
            "Host submit",
        ],
        [
            [labels[key]]
            + [
                f"{row[x]:.4f}"
                for x in (
                    "projection",
                    "householder",
                    "attention_kv",
                    "head",
                    "other_and_gaps",
                    "median_host_ms",
                )
            ]
            for key, row in r["component_timings_ms"].items()
        ],
    )
    stage_rows = []
    for name, s in sorted(r["stages"].items(), key=lambda kv: kv[1]["start"]):
        stage_rows.append(
            [
                name.replace("_", " ").replace("-", " "),
                f"{s['measured_hz']:.2f}",
                f"{s['nvml_avg_power_w']:.3f}",
                f"{s['pytorch_peak_mib']:.3f}",
                f"{s['nvml_peak_mib']:.3f}",
                s["cleanup_bytes"],
                s["post_exit_mib"],
            ]
        )
    stages = table(
        ["Guarded run", "Hz", "W", "Allocator MiB", "Board MiB", "Live B", "Exit MiB"], stage_rows
    )
    return q, speed, loop, gates, latency, stages


def seal(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    for f in files:
        check(not f.is_symlink(), "symlink")
        if f.suffix == ".py":
            check(not any(isinstance(a, ast.Assert) for a in ast.walk(ast.parse(f.read_text()))), str(f))
        if f.suffix not in (".safetensors", ".gz") and f.name != "tokenizer.json":
            check(
                not re.search(
                    r"/h[o]me/[^/]+/|GP[U]_STRIKE|LP[I]-[0-9]|SO[P]-[0-9]|Trac[k] S[0-9]|AUDI[T]-[0-9]|EX[P]-Q[0-9]|C[S]-[0-9]",
                    f.read_text(),
                ),
                str(f),
            )
    if folder == package:
        check(
            not any(
                f.suffix in {".safetensors", ".bin", ".ckpt", ".pth", ".pt", ".gguf"} for f in files
            ),
            "weights",
        )
    (folder / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in files))
    return digest(folder / "SHA256SUMS")


def documents(r):
    q, speed, loop, gates, latency, stages = tables(r)
    win = r["controls"]["winner"]
    selected = r["builds"][win]
    full = r["quality"]["v4"]
    reference = r["quality"]["v3"]
    pin_count = len(selected["w8"])
    parity = max(row["fp64_relative_l2"] for row in r["parity"].values())
    diffs = r["decode"]["graph_token_differences"]
    check(
        not r["clock"]["qualifying"],
        "A gate qualified for live testing. Include the measured run before sealing.",
    )
    delta = f"Against v3, full test perplexity changed by {full['ppl'] - reference['ppl']:+.6f}, KL by {full['kl'] - reference['kl']:+.8f} nats per token and top prediction agreement by {full['top1_pct'] - reference['top1_pct']:+.5f} percentage points."
    opening = (
        f"The validation ranking with scale search gave the lowest control KL of the four adaptive candidates. It keeps {pin_count} of 231 mixer projections in eight bits. {delta}"
        if win == "ranked_multistart"
        else f"{labels[win]} gave the lowest control KL. {delta}"
    )
    protocol = "Each WikiText-2 raw test window starts with token 1 and predicts up to 512 tokens with four recurrent passes. The 32 selection windows cover the first 16,384 positions of the 590 windows (301,616 targets). Only the selected candidate received the full evaluation. KL measures divergence from BF16. Top 1 counts shared predictions."
    ckpt = f"Weight SHA-256 `{selected['model_sha256']}`. The {selected['config_bytes']:,}-byte configuration holds the centroids. A 32-byte digest in the weights binds the tables to this checkpoint."
    flags = "Gate calibration used 512 validation positions. The 512 test positions overlap the quality control windows. Each cell gives held-out flips out of 512, KL from four loops, mean loops and recurrent work saved in percent. The column caps apply to validation."
    bench = "Rates and energy are medians of three interleaved 128 step greedy runs after eight cached warmup steps. Peaks take the maximum. BF16 streams outer layers to meet the memory limit, which adds transfers compared with the historical run."
    clock = "No gate saved 10% of the recurrent work with five or fewer held-out flips. Exit tests include the output stack at every depth. The saved fractions count recurrent layers only and exclude the cost of those tests."
    reload = f"Cold reload matched the logits and losses for 2,048 targets bit for bit, all 128 greedy IDs and the chat response. Graph replay differed from eager on {diffs} of 128 greedy IDs."
    oracle = r["clock"]["oracle"]
    diagnostic = f"Even choosing the first matching exit with hindsight saves only {oracle['zero_pct']:.4f}% at zero flips or {oracle['five_pct']:.4f}% with five flips. The mean step norm rises again after loop two. Loop three has a mean logit margin of {r['clock']['test']['mean_margin'][2]:.3f} against a mean drift bound of {r['clock']['test']['mean_bound'][2]:.3f}."
    before, after = map(sum, zip(*r["squared_errors"].values()))
    improvement = 100 * (1 - after / before)
    extra = r["outside_control"]
    uncertainty = table(
        ["Outside control", "v3", "v4", "Change", "2.5%", "97.5%"],
        [
            [
                label,
                *[f"{v[i]:.7f}" for v in [extra["v3"], extra["v4"], extra["delta"], *extra["limits"]]],
            ]
            for i, label in enumerate(["PPL", "KL", "Top 1 %"])
        ],
    )
    times = r["decode"]["runs"]
    gain = times["graph"]["summary"]["tok_s"] / times["v3"]["summary"]["tok_s"]
    ratio = times["graph"]["summary"]["energy_tok_per_j"] / times["v3"]["summary"]["energy_tok_per_j"]
    aborts = (
        "The first fit stopped on an invalid histogram update. The first ranking attempt stopped at an intermediate allocation check with 2,048 bytes of input IDs still live. Both exited with zero allocations. The corrected runs supply the scores. "
        if "aborted-rank" in r["stages"]
        else ""
    )
    technical = f"""## Outside the selection windows

The other 558 windows contain 285,232 targets. The last two columns describe the paired differences across 4,096 resamples of 93 blocks of six consecutive windows. Shared topics can extend beyond these blocks.

{uncertainty}

## Reconstruction and decode

Each four-bit projection has 16 half-precision centroids. Column signs precede a normalised Walsh transform within groups of 64. A 32,768 bin histogram of group RMS normalised weights supplies the conditional means in the Lloyd-Max fit. Three least squares updates round each scale to half precision. Text never enters the fit.

The six-down comparison kept 557 tensors byte identical, including both vocabulary matrices. A different reduction order changed one sampled scale and one code byte. The ordered check matched both boundary rows of all 231 matrices.

The extra scale search keeps the ranked projections and tables fixed. It tests 17 initial scales from 0.625 to 1.625 times RMS in steps of 0.0625. Each start gets three refits. Each group retains the smallest squared error after half precision reconstruction. Squared error across the 202 four-bit projections fell by {improvement:.3f}%. The control results informed this follow-up.

The ranked arm measures the change in full vocabulary KL after one eight-bit substitution on 128 validation targets, replacing all four uses of shared weights together. It takes positive improvements in descending order per extra byte. The selection rule uses the lowest control KL. Those positions also contribute to the full score.

Teacher forcing reconstructs BF16 weights in tiles. For a single token, four warps rotate activations in registers and share 256 pairs built from the matrix table. The reduction matched ordered FP32 and the BF16 cast bit for bit on {len(r["parity"])} shape and format pairs. The largest L2 error relative to FP64 was {parity:.4g}. The rotation can round differently from dense teacher forcing.

## Cached generation

Graph replay reached {gain:.3f} times the v3 token rate. Each step updates a device cursor, writes keys and values into fixed buffers and copies the convolution and recurrent states in place. The graph retains the eight bit head and all four recurrent passes.

{bench}

{speed}

{scope}

Graph replay recorded {ratio:.3f} times the v3 tokens per joule. Host transfers affect both speed and board utilisation. The BF16 path streamed 2,970 MiB per step. The archived faster BF16 setting exceeded this run's memory limit.

{latency}

The event intervals cover one instrumented step. Projections exclude the vocabulary head. Mixer and attention times exclude their nested projections. Other work includes conditioning, normalisation and gaps. Host submission is a separate median over four steps and overlaps device execution. Event instrumentation adds overhead.

## Recurrence

{loop}

{diagnostic}

The starting state is the output of the input stack. Ratios average successive step norms divided per position. Each exit uses the same final conditioning vector, fourteen output layers, final normalisation and vocabulary projection. Earlier exits retain the four pass schedule.

The strict gate estimates remaining travel by summing a geometric series from the current step norm and most recent ratio, using one for the initial ratio. For each depth it bounds twice the maximum absolute logit change per unit travel by the largest validation value. This empirical envelope gives no distribution free guarantee.

{flags}

{gates}

The adaptive score divides the gap between the top two logits by estimated travel. Each comparison rule searches validation cutoffs for the greatest savings within its flip limit. A decision uses the first eligible exit.

{clock}

## Verification

{reload}

{ckpt}

{aborts}Stage traces include setup and may contain sampling gaps. Each measured decode interval has its own time and gap record.

{stages}
"""
    findings = f"# Four-pass evaluation\n\n{opening}\n\n{protocol}\n\n{q}\n\n{technical}"
    (root / "FINDINGS.md").write_text(findings)
    header = (base / "README.md").read_text().split("---", 2)[1].replace("  - dory2\n", "")
    card = f"""---{header}---

# Adaptive four-bit projections

<p align="center"><a href="./FINDINGS.md">Measurements</a> · <a href="./quant_manifest.json">Weights</a> · <a href="./LICENSE">Licence</a></p>

{opening}

{protocol}

{q}

The table reports the BF16 tensor payload and packed file sizes in bytes. Embeddings and the vocabulary head use eight bits in every packed arm. The remaining non-mixer parameters retain BF16 precision.

{ckpt}

## Local inference

Keep the configuration, tokenizer, source and weight file together. The loader uses the supplied local architecture. The portable path reconstructs bounded tiles. The accelerated single-token path on compute capability 8.6 compiles the adjacent device source on first use.

```python
from pathlib import Path
import torch
from tokenizers import Tokenizer
from dory_lut4_v4 import load_packed, generate

folder = Path.cwd()
tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
model = load_packed(folder, device="cpu", accelerated=False)
ids = [1] + tok.encode("The sum of 17 and 25 is", add_special_tokens=False).ids
print(tok.decode(list(generate(model, torch.tensor([ids]), 16))))
```

<details><summary>Custom infrastructure and verification</summary>

The loader and the byte-pair kernel are included here. Four warps process eight rows at a time. Each warp applies the signed transform before the dot product. Ordered FP32 bit differences totalled zero. The maximum relative L2 error against FP64 was {parity:.4g}.

{reload}

{clock}

</details>

### Energy Efficiency & Power Profile

**Provisional Uncontrolled Laptop Telemetry (Not a Controlled Efficiency Claim)**

{scope}

{bench}

{speed}
"""
    (root / "README.md").write_text(card)
    rates = table(
        ["Path", "Median tok/s", "Peak board MiB"],
        [
            [labels[k], f"{a['summary']['tok_s']:.5f}", f"{a['summary']['nvml_peak_mib']:.2f}"]
            for k, a in times.items()
        ],
    )
    guide = f"""# Recurrent inference with adaptive four-bit tables

{opening}

{protocol}

{q}

The pure and six-down variants both lost to v3 on control KL. The ranked variant reduced KL but lost top prediction agreement. Testing 17 starting scales per group with the same ranked projections reduced reconstruction error by {improvement:.3f}%. The first 32 windows informed this choice.

{rates}

Each timed run covers 128 greedy steps after eight warmup tokens. BF16 streams 2,970 MiB per step. Replay writes to fixed cache addresses and advances the attention mask with a device cursor. The raw records contain all three interleaved trials and their board traces.

{loop}

{diagnostic}

{flags}

{gates}

{clock}

## Reproduction

Run `./reproduce.sh` from a fresh copy without the results folder on the original offline host. Use a new release directory. Set `SOURCE`, `PREVIOUS` and `STAGE` to select the cached BF16 snapshot, preceding packed release and new output directory outside this tree. The host guard checks available memory and board occupancy before each stage.

`results/summary.json` contains the measured stages and protocol. Window sums use target count, negative log likelihood, KL and agreement count in that order. Position records contain step norms and margins. The stored thresholds reproduce each exit choice. Board readings exclude CPU and RAM. Laptop thermals were uncontrolled.

{reload}

The ordered reference covers nine four-bit projection shapes, three adapter shapes and nine eight-bit shapes. Run `src/portable.py` to check reconstruction, the linear layer and embedding lookup on the host. The package contains no model weights.
"""
    (package / "README.md").write_text(guide)
    return opening, delta, ckpt, flags, reload


def verify_prose(paths):
    import subprocess

    checker = Path(
        os.environ.get("PROSE_GATE", Path.home() / "Projects/expedition/scripts/verify_apros_gate.py")
    )
    for p in paths:
        subprocess.run(
            [sys.executable, "-I", "-B", str(checker), str(p), "--dupes", "--strict"], check=True
        )


def executive(r, details, seal_a, seal_b):
    opening, delta, ckpt, flags, reload = details
    q, speed, loop, gates, latency, stages = tables(r)
    compact = []
    for name, s in sorted(r["stages"].items(), key=lambda kv: kv[1]["start"]):
        compact.append(
            f"{name.replace('_', ' ').replace('-', ' ')} | {s['pytorch_peak_mib']:.2f} / {s['nvml_peak_mib']:.2f} | {s['cleanup_bytes']} / {s['post_exit_mib']}"
        )
    if len(compact) % 2:
        compact.append(" | | ")
    half = len(compact) // 2
    stage = "| Guarded stage | Allocator / board MiB | Live B / exit MiB | Guarded stage | Allocator / board MiB | Live B / exit MiB |\n|---|---:|---:|---|---:|---:|\n"
    stage += "\n".join(f"| {a} | {b} |" for a, b in zip(compact[:half], compact[half:]))
    text = f"""# Four-pass evaluation on 8 GiB, compute capability 8.6
{opening}

Selection used the first 32 WikiText-2 raw test windows. The full 590 cover 301,616 targets. BF16 bytes count tensor payload. Dashes mark unmeasured cases.

{q}


Three interleaved runs used eight warmup steps and 128 cached tokens. BF16 streamed 2,970 MiB per step. The historical BF16 setup exceeded the board limit.

{speed}

{scope}


{loop}

{flags}

{gates}

No gate saved 10% at five or fewer flips. Even with hindsight, the first matching exit saves {r["clock"]["oracle"]["zero_pct"]:.4f}% at zero flips.

{stage}


{reload}
{ckpt}

Local release checksum list SHA-256 `{seal_a}`.
Source package checksum list SHA-256 `{seal_b}`.
"""
    text = re.sub(r"\n{3,}", "\n\n", text)
    check(len(text.splitlines()) <= 65, "receipt length")
    receipt = Path(os.environ.get("RECEIPT", package.parent / "RECEIPT.md"))
    receipt.write_text(text)
    verify_prose([receipt])


def finish():
    r = collect()
    details = documents(r)
    verify_prose([root / "README.md", root / "FINDINGS.md", package / "README.md"])
    # Drop only this run's intermediate files once reload and quality agree.
    work = root / ".work"
    check(root.resolve().is_relative_to((Path.home() / "hf-releases").resolve()), "release location")
    if work.exists():
        expected = {"ordered.so", "project.so", *arms, *(f"bf16-hidden-{i}.raw" for i in range(148))}
        check(all(p.name in expected for p in work.iterdir()), "unexpected intermediate")
        for folder in arms:
            check(
                {p.name for p in (work / folder).iterdir()}
                == {"config.json", "model.safetensors", "modeling_dory2.py", "configuration_dory2.py"},
                "inventory",
            )
        shutil.rmtree(work)
    seal_a = seal(root)
    seal_b = seal(package)
    executive(r, details, seal_a, seal_b)


if __name__ == "__main__":
    finish()
