from pathlib import Path
import json, statistics, sys

root = Path(__file__).resolve().parents[1]


def read(file):
    return json.loads((root / "results" / (file + ".json")).read_text())


def table(columns, rows):
    return (
        "| "
        + " | ".join(columns.split("|"))
        + " |\n|"
        + " --- |" * len(columns.split("|"))
        + "\n"
        + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)
    )


def nums(items, digits=5):
    return [f"{x:.{digits}f}" for x in items]


def report(summary):
    stages = summary["stages"]
    spec = summary["speculation"]
    quality = summary["quality"]
    lang = summary["language"]
    diagnostic = summary["diagnostic"]
    projections = summary["gemv"]
    bench = read("columns-timing")

    summary_rows = []
    costs = []
    nodes = []
    for key, obj in spec.items():
        d, w = map(int, key)
        k = f"p{d}g{w - 1}"
        for split in ["standard", "fresh"]:
            row = obj[split]
            pair = row["paired"]
            summary_rows.append(
                [
                    d,
                    w,
                    split,
                    min(row["matches"]),
                    row["states"],
                    *nums(pair["fixed"]["absolute"]),
                    *nums(pair[k]["absolute"]),
                    *nums(row["ratio"]),
                ]
            )
            times = row["phase_ms"]
            costs.append(
                [
                    d,
                    w,
                    split,
                    row["cycles"],
                    row["accepted"],
                    f"{row['acceptance'] * 100:.3f}",
                    f"{row['committed']:.4f}",
                    *nums(
                        [
                            times[1],
                            times[3],
                            times[0] + times[2] + times[4],
                            row["need"],
                            row["full_accept_tps"],
                            row["bytes_per_token"] / 2**20,
                            row["kernels_per_token"],
                        ],
                        3,
                    ),
                ]
            )
        g = obj["kernels"]
        weights = obj["bytes"]
        nodes.append(
            [
                d,
                w,
                g["propose"],
                g["finish"],
                g["verify"],
                g["commit_prefix"],
                obj["cycle_kernels"],
                weights["propose"],
                weights["finish"],
                weights["verify"],
                obj["cycle_bytes"],
            ]
        )
    decode = table(
        "d|W|Set|Tokens /384|Caches /9|Fixed tok/s|Fixed tok/J|SSCLV tok/s|SSCLV tok/J|Speed ×|Efficiency ×",
        summary_rows,
    )
    costs = table(
        "d|W|Set|Blocks|Accepted|%|Commit|Draft ms|Verify ms|Other ms|Need|Full tok/s|MiB/token|Kernels/token",
        costs,
    )
    nodes = table(
        "d|W|Propose|Last|Verify|Commit|Kernels|Propose B|Last B|Verify B|Block B",
        nodes,
    )
    quality_rows = []
    for k, label in [("v4", "v4"), ("nf", "NF4"), ("chosen", "v5.1")]:
        q = quality["values"][k]
        t = quality["paired"][k]
        quality_rows.append(
            [
                label,
                *nums([q[x] for x in ("kl", "top1", "ppl", "cal", "temperature")], 6),
                *nums(t["absolute"], 6),
                *nums(t["ratios"], 6),
            ]
        )
    quant = table(
        "Fit|KL|Top-1 %|Raw PPL|Fitted PPL|Temperature|tok/s|tok/J|Speed ×|Efficiency ×",
        quality_rows,
    )
    language_rows = []
    for seed, x in lang.items():
        for policy, y in x["table"].items():
            language_rows.append(
                [
                    seed,
                    policy,
                    *nums(
                        [
                            y["ppl"],
                            y["rolling"],
                            y["exits"] * 100,
                            y["live_exits"] * 100,
                        ],
                        4,
                    ),
                    *nums(y["absolute"], 4),
                    *nums(y["ratios"], 5),
                ]
            )
    language = table(
        "Seed|Policy|Test PPL|Rolling PPL|Test exit %|Live exit %|tok/s|tok/J|Speed ×|Efficiency ×",
        language_rows,
    )
    stage_table = table(
        "Stage|Samples|Hz|Gap ms|Timed gap ms|Peak MiB|W|J/unit|Units/J|Wh|Live B|After MiB",
        [
            [
                name,
                item["sample_count"],
                *nums(
                    [
                        item["measured_hz"],
                        1000 * item["max_sample_gap_s"],
                        1000 * item["timed_gap"],
                        item["nvml_peak_mib"],
                        item["nvml_avg_power_w"],
                    ],
                    3,
                ),
                *nums(
                    [
                        item["energy_j_per_tok"],
                        item["energy_tok_per_j"],
                        item["energy_wh_run"],
                    ],
                    6,
                ),
                item["cleanup_bytes"],
                item["post"],
            ]
            for name, item in stages.items()
        ],
    )
    total = sum(t["sample_count"] for t in stages.values())
    peak = max(t["nvml_peak_mib"] for t in stages.values())
    gap = max(t["max_sample_gap_s"] for t in stages.values())
    tgap = max(t["timed_gap"] for t in stages.values())
    wh = sum(t["energy_wh_run"] for t in stages.values())
    telemetry = f"The {len(stages)} stages recorded {total:,} NVML readings within stage boundaries and {wh:.4f} Wh. Peak sampled memory was {peak:.4f} MiB. The longest gap was {gap * 1000:.2f} ms across stages and {tgap * 1000:.2f} ms inside timed windows. Every stage ended at zero allocated bytes and {max(t['post'] for t in stages.values())} MiB or less after exit."
    disclaimer = read("quality-dev.nvml")["disclaimer"]
    layer = diagnostic["layer"]
    sensitive = table(
        "Group|Restorations lowering loss|Mean absolute change|Largest decrease|Largest increase",
        [
            [
                label,
                sum(z < 0 for z in values),
                f"{statistics.mean(map(abs, values)):.7f}",
                f"{min(values):+.7f} at {a + values.index(min(values))}",
                f"{max(values):+.7f} at {a + values.index(max(values))}",
            ]
            for a, b, label in [
                (0, 14, "Input (14)"),
                (14, 38, "Shared (24)"),
                (38, 52, "Output (14)"),
            ]
            for values in [[layer[str(i)] for i in range(a, b)]]
        ],
    )
    layers = table(
        "Input|Change|Shared|Change|Shared|Change|Output|Change",
        [
            [
                z
                for base, limit in [(0, 14), (14, 26), (26, 38), (38, 52)]
                for z in (
                    [i + base, f"{layer[str(i + base)]:+.8f}"]
                    if i + base < limit
                    else ["", ""]
                )
            ]
            for i in range(14)
        ],
    )
    trials = table(
        "Weight|α|Floor|Tail α|KL|Top-1 %|Raw PPL|Fitted PPL",
        [
            [
                ["Uniform", "Weighted"][v],
                a,
                f,
                a / 2 if g else a,
                *nums([row[k] for k in ("kl", "top1", "ppl", "cal")], 6),
            ]
            for row in list(read("quality-dev")["arms"].values())[1:]
            for v, a, f, g in [row["recipe"]]
        ],
    )
    fixed = spec["24"]["bytes"]["fixed"]
    kernels = spec["24"]["kernels"]["fixed"]
    exact = sum(v[k]["states"] for v in spec.values() for k in ("standard", "fresh"))
    old = sum(v["prior_matches"] for v in spec.values())
    best = max(
        (v[k]["ratio"][0], name, k)
        for name, v in spec.items()
        for k in ("standard", "fresh")
    )
    tight = max(
        min(v[k]["ratio"][i] for k in ("standard", "fresh") for i in range(2))
        for v in spec.values()
    )
    observed = min(
        min(v[k]["matches"]) for v in spec.values() for k in ("standard", "fresh")
    )
    ss = f"Every round matched {observed} of 384 tokens on each prompt set. Final cache hashes agreed on {exact} of 108 paired prompt runs. The fixed control also matched the earlier standard tokens and cache hashes in {old} of 54 runs."
    verdict = f"The highest speed ratio was {best[0]:.5f}× at depth {best[1][0]} and width {best[1][1]} on the {best[2]} set. Speed and efficiency each had to reach 1.15× on both sets. Even the best setting fell to {tight:.5f}× on its weakest comparison."
    timing = table(
        "W|Serial ms|Chunk ms|Speed ×",
        [
            [width, *nums(row["ms"] + [row["ratio"]], 6)]
            for width, row in projections["timing"].items()
        ],
    )
    flip_rows = []
    for seed, record in lang.items():
        name = record["selected"]
        v = record["table"][name]
        flip_rows.append(
            [
                seed,
                name,
                v["live_early"],
                v["depth_switches"],
                v["flips_vs_A"],
                v["flips_vs_B"],
                v["flips_vs_C25"],
                v["compared_depths"],
                *nums([v["delta_vs_A_pct"], v["delta_vs_B_pct"]], 5),
            ]
        )
    flips = table(
        "Seed|Choice|Early|Switches|vs A|vs B|Flips|Compared|PPL vs A %|PPL vs B %",
        flip_rows,
    )
    comparison = quality["windows"]
    ratios = quality["paired"]["chosen"]["ratios"]
    selected = quality["selected"]
    reference = lang["11"]
    sample = spec["24"]["fresh"]
    details = summary["independence_details"]
    tot = sum(
        sum(v[split]["matches"])
        for v in spec.values()
        for split in ("standard", "fresh")
    )
    # The interpretation below describes this particular capture. Reject
    # another experiment rather than attaching these conclusions to it.
    if not (
        summary["gates"] == [False, False, False]
        and summary["independence"]
        and observed == 384
        and exact == 108
        and old == 54
        and projections["max_ulp"] == projections["native_ulp"] == 0
        and selected == [0, 0.75, 0.01, True]
        and max(ratios) < 0.995
        and quality["wins"] == dict(kl=True, top1=True, ppl=False, cal=False)
        and quality["values"]["v4"]["ppl"]
        < quality["values"]["chosen"]["ppl"]
        < quality["values"]["nf"]["ppl"]
        and quality["values"]["chosen"]["cal"]
        > max(quality["values"][k]["cal"] for k in ("v4", "nf"))
        and all(
            x["selected"] == "C80"
            and min(x["table"]["C80"]["ratios"]) > 1.54
            and x["table"]["C80"]["delta_vs_B_pct"] < 0
            and all(x["table"][k]["dominated_by_A"] for k in x["thresholds"])
            for x in lang.values()
        )
    ):
        raise ValueError("Review conclusions against the new measurements")
    core = f"""**Exact decoding passed parity and failed the speed and energy targets.** {ss}

{verdict}

**Keep v4.** SphereMap v5.1 improved KL and Top-1 against both controls. Raw perplexity fell against NF4 but rose against v4. Fitted perplexity rose against both. Speed reached {100 * ratios[0]:.5f}% of v4 and tokens per board joule reached {100 * ratios[1]:.5f}%. Each had to reach 99.5%.

**Two passes won on all three seeds.** Adaptive depth beat four passes on perplexity and delivered over 1.54× the speed and board efficiency. The dedicated two-pass model gave lower perplexity, higher throughput and more tokens per joule than every adaptive setting."""
    projection = f"The first BF16 kernel matched its own scalar calls but differed from the library on {projections['first_version_diff']:,} outputs. Matching each shape's reduction order cut this to {projections['native_diff']} of {projections['values']:,} across 77 projections and three widths. The maximum difference was {projections['native_ulp']} units in the last place (ULP). The new kernel also matched its own width-one calls."
    results = f"""# Which work could the model skip?

{core}

## Exact speculative decoding

The decoder (SSCLV) reused the first d passes and skipped the output layers while drafting. Clearing {details["2"][0]:,} later cache elements at depth two and {details["3"][0]:,} at depth three left the early states and histories unchanged. Maximum absolute differences were {details["2"][1]} and {details["3"][1]}. This test held the next input fixed. A changed prediction could still alter that input.

Each head occupied {spec["24"]["head_bytes"]:,} bytes. Each setting ran three paired rounds per set. The token column gives the lowest match count in any round. The cache column counts matches across all nine paired hashes per set. The absolute columns give median rates. Ratios are medians of paired ratios throughout.

{decode}

### What a rejected draft costs

At depth two and width four on fresh prompts, the decoder spent {sample["phase_ms"][1]:.2f} ms drafting and {sample["phase_ms"][3]:.2f} ms verifying a block. It committed {sample["committed"]:.3f} tokens on average. At that block time it needed {sample["need"]:.3f} to reach the speed target.

A block accepts consecutive correct proposals up to the first error. Each block makes W minus one proposals and commits one correction or bonus token as well as the accepted proposals. The last two timing estimates show the tokens needed per block for 1.15× speed and the rate if all W positions commit.

{costs}

Times are mean synchronised wall intervals per block. Other includes setup, rewind, the host decision and commit. The fixed remainder contributes to overall rates, weight bytes and graph kernel counts per token. The full-acceptance estimate excludes the remainder. It is conditional on the measured times.

### Graph and weight counts

The fixed graph contains {kernels:,} kernel nodes and uses {fixed:,} logical weight bytes per token. A proposal graph runs W minus one times. The last input skips the draft head. Verification and commit run once each. Snapshot and rewind have no kernel nodes.

{nodes}

The first five count columns give graph kernel nodes. B denotes bytes. Hooks counted matrix payloads, scales, the embedding row and draft head parameters at capture. Repeated uses count separately. The tally excludes small auxiliary arrays, activation traffic and cache copies. These counts cannot establish physical memory traffic.

### BF16 projection timing

{projection}

{timing}

Each time covers all 77 projections for W inputs. Serial runs the original single-token library calls. Chunk reuses each row for all W inputs. Each graph ran {bench["warmups"]} warmups, then {bench["repeats"]} replays per timed round. The table gives medians over five paired rounds. These times isolate the projections from the rest of the verifier.

## SphereMap four-bit weights

The earlier 4B fit used α = 0.25 and a 10% floor. Repeating the earlier test gave raw perplexity (PPL) of {diagnostic["ppl"][0]:.6f} for v4 and {diagnostic["ppl"][1]:.6f} for v5. Mean loss rose by {diagnostic["delta"]:.8f} nats per token.

The hardest 21 positions under v4 contributed {diagnostic["v4"][0]:+.8f} nats per token. The other 2,027 contributed {diagnostic["v4"][1]:+.8f}. Ranking by v5 instead gives {diagnostic["v5"][0]:+.8f} and {diagnostic["v5"][1]:+.8f}. Both rankings put most of the increase outside the hardest 1%.

Restoring one layer at a time to v4 gave these changes in mean raw loss relative to v5. Negative changes favour the restored layer.

{sensitive}

### Fresh test

Validation selected uniform weights, a 1% floor, α = 0.75 for layers 0 through 37 and α = 0.375 for the output layers. Raw and fitted validation PPL fell from {quality["dev"]["v4"][0]:.5f} and {quality["dev"]["v4"][1]:.5f} to {quality["dev"]["chosen"][0]:.5f} and {quality["dev"]["chosen"][1]:.5f}. The gain disappeared on the fresh test.

{quant}

Each fresh window contained 256 tokens. The aggregate scores decide the test. Counting wins by window shows how often the direction changed across the text.

{table("Windows won by v5.1|KL|Top-1|Raw PPL|Fitted PPL", [[label, *[f"{n}/8" for n in comparison[key]]] for key,label in (("v4","Against v4"),("nf","Against NF4"))])}

Six paired rounds timed 64 generated tokens each from the first fresh window. The main comparison uses the same decoder for both fits. Against the original v4 loader the paired ratios were {quality["native"][0]:.6f}× for speed and {quality["native"][1]:.6f}× for tokens per joule. The small margins around the threshold leave the size of any hardware penalty uncertain.

## Causal language modelling

Each arm had {reference["params"]:,} parameters and trained on {reference["train"]:,} targets. Full WikiText-2 test perplexity covers {reference["test"]:,} predictions. The rolling columns cover the 2,048 timed queries per round. A uses two passes and B uses four. C labels the target exit percentage. All three validation runs chose C80.

{language}

![Test perplexity against tokens per second and tokens per board joule for each policy and seed](results/pareto.svg)

More early exits raised throughput and efficiency while increasing perplexity within C. The adaptive policy had to beat A on perplexity, stay within 1.5% of B and reach 1.20× both rates against B. A dominated the entire curve on these three axes after one training epoch.

### Which predictions changed?

{flips}

The first two counts give early exits in 2,048 rolling queries and depth switches between successive queries. The next two count disagreements with A and B. To isolate depth, we compared queries where C80 exited at two passes and C25 continued to four. A flip means the first choice changed on the same input.

Where every policy exited early, we have no four-pass prediction from C. The dispatcher matched direct execution on 16 checks per policy and seed. Repeating the same queries across five timed rounds gave identical recorded predictions, losses and decisions.

## Board observations

{disclaimer}

{telemetry}

Stage rates use the work count and energy across the entire stage. Training targets, projection inputs and generated tokens are different units. Use the timed comparisons above for inference. Zero in the timed gap column means the stage supplied no timed comparisons. Live B gives the final tensor allocation in bytes.

{stage_table}

The first two stages used a polling thread. Their longest gaps occurred outside timed comparisons. Later stages used a separate polling process under the same guard. The compressed traces retain the timestamps.

## Single-layer restorations

{layers}

## Validation sweep

The first 16 rows for each weighting cover the full grid. Its last row halves the output exponent of that weighting's best grid point.

{trials}
"""
    return results, dict(
        core=core,
        projection=projection,
        timing=timing,
        decode=decode,
        costs=costs,
        nodes=nodes,
        quant=quant,
        language=language,
        flips=flips,
        telemetry=telemetry,
        disclaimer=disclaimer,
        total_tokens=tot,
        stage_table=stage_table,
    )


if __name__ == "__main__":
    data = (
        json.loads(Path(sys.argv[1]).read_text())
        if len(sys.argv) > 1
        else read("summary")
    )
    print(report(data)[0], end="")
