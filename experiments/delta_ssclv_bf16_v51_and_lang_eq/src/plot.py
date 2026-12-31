"""Render the measured depth policies on shared scales without a plotting library."""

import json
import sys
from pathlib import Path


def render(language):
    colours = {
        "A": "#ab482c",
        "B": "#1b2938",
        "C25": "#153c87",
        "C50": "#08699a",
        "C65": "#008380",
        "C80": "#409643",
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1170 830" width="1170" height="830">',
        "<title>WikiText-2, perplexity against throughput and board efficiency</title>",
        '<rect width="1170" height="830" fill="#fafbfc"/>',
        '<g font-family="sans-serif" fill="#172941">',
    ]

    def label(x, y, t, size=14, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{t}</text>'
        )

    def marker(key, x, y, tip):
        colour = colours[key]
        if key in "AB":
            shape = f'<rect x="{x - 6:.2f}" y="{y - 6:.2f}" width="12" height="12"'
            end = "rect"
        else:
            shape = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6"'
            end = "circle"
        svg.append(
            f'{shape} fill="{colour}" stroke="white" stroke-width="1.2"><title>{tip}</title></{end}>'
        )

    label(34, 42, "Depth and prediction quality on WikiText-2", 26)
    label(
        34,
        70,
        "Lower perplexity is better. The horizontal axes show median batch-one rates over five rounds.",
        16,
    )
    for j, k in enumerate(colours):
        text = {"A": "A, two passes", "B": "B, four passes"}.get(k, k[1:] + "% target")
        marker(k, 45 + 180 * j, 106, text)
        label(61 + 180 * j, 111, text)
    points = [r for seed in language.values() for r in seed["table"].values()]

    def span(a):
        lo, hi = min(a), max(a)
        pad = max((hi - lo) * 0.08, 0.01)
        return lo - pad, hi + pad

    y0, y1 = span([r["ppl"] for r in points])
    for col, (seed, info) in enumerate(language.items()):
        table = info["table"]
        x = 94 + col * 374
        label(x + 142, 150, "Seed " + str(seed), 18, "middle")
        for axis in range(2):
            y = 172 + axis * 317
            x0, x1 = span([r["absolute"][axis] for r in points])

            def coord(row):
                return (
                    x + 284 * (row["absolute"][axis] - x0) / (x1 - x0),
                    y + 224 * (y1 - row["ppl"]) / (y1 - y0),
                )

            svg.append(
                f'<rect x="{x}" y="{y}" width="284" height="224" fill="white" stroke="#bfcbd4"/>'
            )
            for i in range(5):
                yt = y + 56 * i
                svg.append(f'<path d="M{x} {yt} h284" stroke="#dbe4eb"/>')
                label(x - 8, yt + 5, f"{y1 - i * (y1 - y0) / 4:.2f}", 13, "end")
                label(
                    x + 71 * i, y + 245, f"{x0 + i * (x1 - x0) / 4:.1f}", 13, "middle"
                )
            if col == 0:
                svg.append(
                    f'<text transform="translate(20 {y + 112}) rotate(-90)" font-size="14" text-anchor="middle">Test perplexity</text>'
                )
            label(
                x + 142,
                y + 272,
                ["Tokens per second", "Tokens per board joule"][axis],
                15,
                "middle",
            )
            coords = " ".join(
                "%.2f,%.2f" % coord(table[k]) for k in colours if k.startswith("C")
            )
            svg.append(
                f'<polyline points="{coords}" fill="none" stroke="#547da0" stroke-width="2"/>'
            )
            for k in colours:
                r = table[k]
                marker(
                    k,
                    *coord(r),
                    f"{k}, PPL {r['ppl']:.5f}, {r['absolute'][0]:.3f} tok/s, {r['absolute'][1]:.4f} tok/J",
                )
    label(
        34,
        804,
        "Lines connect increasing validation exit targets. The timing inputs are rolling 128-token histories. Power covers the board only.",
        14,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    print(
        render(
            json.loads(
                Path(
                    sys.argv[1]
                    if len(sys.argv) > 1
                    else Path(__file__).resolve().parents[1] / "results/summary.json"
                ).read_text()
            )["language"]
        ),
        end="",
    )
