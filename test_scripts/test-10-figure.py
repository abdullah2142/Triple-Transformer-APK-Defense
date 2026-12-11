"""Figure for test 10: text-only minus DFG-aware accuracy, by data source.

Reads the JSON written by test-10-per-source-dfg.py for the paper's 18 runs
and draws one forest plot in the style of the paper's noise_band figure:
grey open circles for the individual seeds, and the paired mean with its 95%
confidence interval (blue dot if p >= 0.05, red diamond if p < 0.05,
uncorrected).

    python test_scripts/test-10-figure.py \
        --json results/test10_paper/test10_per_source_dfg.json \
        --out  per_source_dfg.pdf
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

BACKBONES = ["CodeBERT", "GraphCodeBERT", "UniXcoder"]
# (key in the JSON, label in the figure). Juliet is left out: every model is
# at or near 100% there, so its difference carries no information.
GROUPS = [
    ("All", "All sources"),
    ("Draper+Devign (named C/C++)", "Draper + Devign: named C/C++"),
    ("LVDAndro, balanced", "LVDAndro, balanced braces"),
    ("LVDAndro, unbalanced", "LVDAndro, unbalanced braces"),
]
BLUE, RED, GREY = "#4C72B0", "#C44E52", "#999999"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = json.load(open(args.json, encoding="utf-8"))
    summary, pairs, sizes = d["summary"], d["pairs"], d["subsets"]

    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.1, 6.9))

    gap = 4.6
    yticks, ylabels = [], []
    for g, (key, label) in enumerate(GROUPS):
        top = -g * gap
        n = sizes[key]
        title = f"{label}  (n = {n:,})"
        ax.text(0.015, top + 0.95, title, transform=blended_transform_factory(ax.transAxes, ax.transData),
                ha="left", va="center", fontweight="bold", fontsize=11)
        if g:
            ax.axhline(top + 1.6, color="#dddddd", lw=0.8, zorder=0)
        for i, bb in enumerate(BACKBONES):
            y = top - i
            s = summary[bb][key]
            sig = s["p"] < 0.05
            col = RED if sig else BLUE
            for r in pairs[bb][key]:
                ax.plot(r["delta"], y + (0.18 if r["seed"] == 42 else -0.18 if r["seed"] == 123 else 0.0),
                        "o", mfc="none", mec=GREY, mew=1.2, ms=6, zorder=3)
            ax.errorbar(s["mean"], y, xerr=[[s["mean"] - s["ci_low"]], [s["ci_high"] - s["mean"]]],
                        fmt="D" if sig else "o", color=col, ms=9 if sig else 8, lw=2, capsize=4, zorder=4)
            yticks.append(y)
            ylabels.append((f"{bb}, $p$ = {s['p']:.3f}" + (" *" if sig else ""), col))

    ax.axvline(0, color="#888888", lw=1.2, zorder=1)
    ax.set_yticks(yticks)
    ax.set_yticklabels([t for t, _ in ylabels])
    for tick, (_, col) in zip(ax.get_yticklabels(), ylabels):
        tick.set_color(col)
    ax.set_ylim(-(len(GROUPS) - 1) * gap - 2.6, 1.6)
    ax.set_xlim(-1.3, 1.8)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Text-only minus DFG-aware accuracy (points)")
    ax.set_title("Text minus DFG by source, 95% CI (3 seeds)", fontweight="bold", loc="right")

    handles = [
        Line2D([], [], ls="none", marker="o", mfc="none", mec=GREY, mew=1.2, ms=6,
               label="individual seed (42, 123, 7)"),
        Line2D([], [], ls="none", marker="D", color=RED, ms=9, label=r"paired mean $\pm$ 95% CI, $p<0.05$"),
        Line2D([], [], ls="none", marker="o", color=BLUE, ms=8, label=r"paired mean $\pm$ 95% CI, not significant"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.30, -0.10), fontsize=10.5, frameon=True, ncol=1)
    fig.savefig(args.out, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
