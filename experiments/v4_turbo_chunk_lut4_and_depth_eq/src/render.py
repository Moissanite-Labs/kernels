"""Deterministic public tables and the paired-ratio graphic."""

from html import escape

DISCLAIMER = (
    "Uncontrolled laptop. Board only, excluding CPU and RAM. Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
LABEL = dict(
    v4="Reference",
    nf="Matched NF4",
    bnb="Library NF4",
    bnb_cached="Library NF4 cached",
    turbo="Turbo",
    ref="Reference",
    fixed="Turbo",
    lookup="Lookup",
)


def verdict(ok):
    return "PASS" if ok else "FAIL"


def tables(summary):
    q = summary["quality"]
    first = summary["prototype"]
    dec = summary["decode"]
    spec = summary["lookup"]
    lines = []

    def para(t):
        lines.extend([t, ""])

    def table(titles, rows):
        def row(items):
            lines.append("| " + " | ".join(map(str, items)) + " |")

        row(titles.split("|"))
        row(["---"] * len(titles.split("|")))
        for r in rows:
            row(r)
        lines.append("")

    para("# Four-bit decoding and adaptive depth")
    para(
        "The measurements use one 8 GiB SM 86 GPU. Rates are medians across rounds. Each relative rate is the median of ratios within paired rounds."
    )
    para(DISCLAIMER)
    table(
        "Test|Decision",
        zip(
            [
                "Six comparisons against both NF4 controls",
                "Prompt lookup across both suites",
                "Adaptive depth across three seeds",
            ],
            map(verdict, summary["gates"]),
        ),
    )
    para("![Paired speed and energy efficiency ratios](results/paired.svg)")
    para("## Variation across rounds")

    def ranges(label, table, candidate, base):
        pairs = list(
            zip(table[candidate]["paired"], table[base]["paired"], strict=True)
        )
        values = [[a[i] / b[i] for a, b in pairs] for i in (0, 1)]
        return [
            label,
            len(pairs),
            *[f"{v:.4f}" for col in values for v in (min(col), max(col))],
        ]

    spans = [
        ranges("Turbo / " + LABEL[key], dec["table"], "turbo", key)
        for key in dec["ratios"]
    ]
    spans.extend(
        ranges("Lookup " + key + " / Turbo", value["table"], "lookup", "fixed")
        for key, value in spec["suites"].items()
    )
    spans.extend(
        ranges("C / B, seed " + str(d["seed"]), d["table"], "C", "B")
        for d in summary["depths"]
    )
    table("Comparison|Rounds|Min speed|Max speed|Min efficiency|Max efficiency", spans)
    para(
        "The ranges describe the observed rounds. Power readings can lag a change in load, especially on short runs. Repeating a fixed set of prompts measures timing variation on those inputs."
    )
    para("## Where the time went")
    para(
        "The first two columns give milliseconds per token with a host check after each replay and with queued replays. The remaining columns give device times from a separate four-step trace. Dense includes adapters and conditioning. Attention counts the attention kernel. Mean and reciprocal square root cover part of normalisation. Other includes the remaining elementwise work."
    )
    table(
        "Path|Host check|Queued|Four-bit|Eight-bit|Dense|Attention|Mean and rsqrt|Other",
        [
            [LABEL[k]]
            + [
                f"{v[a]:.3f}"
                for a in (
                    "wall",
                    "queued",
                    "lut",
                    "direct",
                    "dense",
                    "attention",
                    "norm_ops",
                    "other",
                )
            ]
            for k, v in summary["profile"].items()
        ],
    )
    para("## Quality and decode")
    para(
        "Eight windows contribute 2,048 predictions. The two v4 paths use identical prefill. The separate single-token comparison covers six prompts of 64 steps each."
    )
    rows = []
    for key, r in dec["table"].items():
        kl, one, raw, fit = q[key.removesuffix("_cached")]
        t, e = r["rates"]
        rows.append(
            [
                LABEL[key],
                f"{kl:.7f}",
                f"{one:.4f}",
                f"{raw:.5f}",
                f"{fit:.5f}",
                f"{t:.4f}",
                f"{e:.6f}",
            ]
        )
    table("Path|KL|Top-1 %|Raw PPL|Fitted PPL|tok/s|tok/J", rows)
    para(
        f"Turbo changed {dec['flips']} of 384 greedy choices. The largest absolute logit difference was {dec['delta']:.7g}. Full logit hashes matched in {dec['hashes']} of 6 rounds."
    )
    table(
        "Turbo divided by|Speed|Efficiency|Strict wins out of six",
        [
            [LABEL[k], f"{t:.4f}", f"{e:.4f}", sum(dec["axes"][k])]
            for k, (t, e) in dec["ratios"].items()
        ],
    )
    a, b = first["ratios"]["bnb"]
    para(
        f"The first kernel used a 16-entry table and recomputed conditioning. It reached {first['table']['turbo']['rates'][0]:.3f} tok/s, or {a:.4f} times the library speed and {b:.4f} times its efficiency. The final variant uses a table of pairs and caches conditioning. The extra cached library row tests the same optimisation on the control."
    )
    para("## Verification")
    para(
        "The serial path processes one vector at a time. A chunk processes the full width. Rates count vectors per second through the projection inventory. The mismatch count compares both paths with the scalar reference. The value count includes each output once."
    )
    rows = []
    for rec in summary["micro"]:
        tab = rec["table"]
        rows.append(
            [
                "LUT4" if rec["kind"] == "lut" else "BF16",
                rec["width"],
                rec["n"],
                rec["diff"],
                f"{tab['serial']['rates'][0]:.2f}",
                f"{tab['chunk']['rates'][0]:.2f}",
                f"{tab['chunk']['relative'][0]:.4f}",
            ]
        )
    table("Projection|Width|Values|Mismatches|Serial|Chunk|Speed ratio", rows)
    rows = []
    for suite, r in spec["suites"].items():
        for arm, measurement in r["table"].items():
            t, e = measurement["rates"]
            u, v = measurement["relative"]
            rows.append(
                [suite, LABEL[arm], f"{t:.4f}", f"{e:.6f}", f"{u:.4f}", f"{v:.4f}"]
            )
    table("Suite|Path|tok/s|tok/J|Speed vs Turbo|Efficiency vs Turbo", rows)
    titles = ["Code edit", "CSV", "Quotation", "Potluck", "City", "Essay"]
    table(
        "Prompt|Blocks|Accepted|Scalar steps|Speed vs Turbo|Efficiency vs Turbo",
        [
            [
                titles[v["index"]],
                v["blocks"],
                v["accepted"],
                v["scalar"],
                *[f"{x:.4f}" for x in v["ratios"]],
            ]
            for suite in spec["suites"].values()
            for v in suite["prompts"]
        ],
    )
    para(
        "Block, acceptance and scalar counts cover all three rounds per prompt. The suite decision uses the pooled time and joules for all three prompts in each round."
    )
    for suite, r in spec["suites"].items():
        outcome = (
            f"It accepted {r['accepted']} of {r['attempts']} proposed tokens."
            if r["attempts"]
            else "No suffix qualified for verification."
        )
        tokens = ", ".join(map(str, r["match"]))
        states = ", ".join(map(str, r["states"]))
        parity = (
            "All 384 tokens and all three final caches matched in each of three rounds."
            if min(r["match"]) == 384 and min(r["states"]) == 3
            else f"The rounds matched {tokens} of 384 tokens and {states} of three caches."
        )
        para(
            f"Suite {suite} ({verdict(r['passed'])}). {parity} {outcome} A suffix search averaged {r['draft_us']:.2f} microseconds over {r['calls']} calls."
        )
    u, v = spec["suites"]["A"]["over"]
    para(
        f"On A, lookup reached {u:.4f} times the reference speed and {v:.4f} times the reference efficiency. The host draft uses no device memory. The width-{spec['width']} verifier reserves {spec['snapshot'] / 2**20:.2f} MiB for state snapshots, in addition to graph storage."
    )
    if spec["suites"]["B"]["attempts"] == 0:
        para(
            "On the prose prompts the host always fell back to the scalar graph. These prompts measure the cost of a missed lookup. They give no estimate of the penalty from a misleading match."
        )
    para("## Adaptive depth")
    para(
        "Each token scored here is one answer after a fresh 128-position history. Loss is mean negative log probability in nats. Accuracy on hard queries covers chains of three and four hops."
    )
    rows = []
    for d in summary["depths"]:
        for arm, r in d["table"].items():
            t, e = r["rates"]
            rows.append(
                [
                    d["seed"],
                    arm,
                    f"{r['acc']:.4f}",
                    f"{r['hard']:.4f}",
                    f"{r['loss']:.7f}",
                    f"{t:.2f}",
                    f"{e:.4f}",
                ]
            )
    table("Seed|Arm|Accuracy %|Hard %|Loss|tok/s|tok/J", rows)
    rows = []
    for d in summary["depths"]:
        t, e = d["table"]["C"]["relative"]
        rows.append(
            [
                d["seed"],
                d["limit"],
                f"{d['exits']:.2f}",
                f"{t:.4f}",
                f"{e:.4f}",
                verdict(all(r["repeat"] for r in d["table"].values())),
                verdict(d["passed"]),
            ]
        )
    table(
        "Seed|Margin|Early %|C/B speed|C/B efficiency|Identical repeats|Decision", rows
    )
    para("## Board measurements")
    para(
        "Stage totals include loading, compilation and cleanup. The rate comparisons above use synchronised measurement windows alone. Peak and post-exit memory are in MiB."
    )
    table(
        "Stage|Hz|Mean W|Wh|Peak|Post",
        [
            [
                name,
                f"{r['measured_hz']:.2f}",
                f"{r['nvml_avg_power_w']:.3f}",
                f"{r['energy_wh_run']:.5f}",
                f"{r['nvml_peak_mib']:.2f}",
                r["post"],
            ]
            for name, r in summary["stages"].items()
        ],
    )
    para(
        "Each stage ended with zero live tensor bytes. The [summary](results/summary.json) includes the paired rates and the largest sampling gap for each stage."
    )
    return "\n".join(lines)


def figure(summary):
    data = [("Turbo / " + LABEL[k], v) for k, v in summary["decode"]["ratios"].items()]
    data.extend(
        ("Lookup " + s + " / Turbo", d["table"]["lookup"]["relative"])
        for s, d in summary["lookup"]["suites"].items()
    )
    data.extend(
        ("C / B, seed " + str(d["seed"]), d["table"]["C"]["relative"])
        for d in summary["depths"]
    )
    H = 137 + len(data) * 54
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{H}" viewBox="0 0 880 {H}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/><g font-family="sans-serif" fill="#10283e" font-size="15">',
        '<text x="22" y="32" font-size="22" font-weight="bold">Paired median ratios</text>',
        '<text x="22" y="59">The vertical line marks equal rates. Higher values favour the first path.</text>',
    ]
    scale = 520 / max(2.1, max(max(v) for _, v in data))
    for j, (label, values) in enumerate(data):
        y = 108 + 54 * j
        svg.append(f'<text x="22" y="{y + 5}">{escape(label)}</text>')
        for i, (value, color) in enumerate(zip(values, ("#116675", "#a14116"))):
            w = scale * value
            top = y - 17 + 19 * i
            svg.append(
                f'<rect x="264" y="{top}" width="{w:.2f}" height="15" rx="2" fill="{color}"/><text x="{272 + w:.2f}" y="{top + 13}">{value:.3f}</text>'
            )
    svg.append(
        f'<path d="M{264 + scale:.2f} 80 V{H - 45}" stroke="#142435" stroke-dasharray="3 3" stroke-width="2"/>'
    )
    svg.append(
        f'<text x="264" y="{H - 16}" fill="#116675">Tokens per second</text><text x="475" y="{H - 16}" fill="#a14116">Tokens per joule</text></g></svg>'
    )
    return "\n".join(svg) + "\n"
