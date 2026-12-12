"""Figures for test 10: text-only vs DFG-aware attention, by data source.

Reads the JSON written by test-10-per-source-dfg.py for the paper's 18 runs
and draws two figures:

  --out-gap     paired differences (text-only minus DFG-aware accuracy) per
                subset, the three backbones side by side, each with its three
                seeds and the paired mean with a 95% confidence interval.
  --out-paired  the accuracies behind those differences: one panel per source,
                text-only and DFG-aware accuracy for each backbone, with the
                three seeds joined so the pairing stays visible.

    python test_scripts/test-10-figure.py \
        --json results/test10_paper/test10_per_source_dfg.json \
        --out-gap per_source_dfg.pdf --out-paired per_source_accuracy.pdf

Colours follow the Okabe-Ito palette and every backbone also has its own
marker shape, so the figures read in greyscale and for colour-blind readers.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

BACKBONES = ["CodeBERT", "GraphCodeBERT", "UniXcoder"]
SHORT = {"CodeBERT": "CB", "GraphCodeBERT": "GCB", "UniXcoder": "UniX"}
COLOR = {"CodeBERT": "#0072B2", "GraphCodeBERT": "#E69F00", "UniXcoder": "#009E73"}
MARKER = {"CodeBERT": "o", "GraphCodeBERT": "s", "UniXcoder": "^"}
INK, MUTED, GRID = "#222222", "#555555", "#e2e2e2"

# Subsets for the gap figure, top to bottom: (key in the JSON, label).
# Juliet is left out: every model is at or near 100% there.
GAP_ROWS = [
    ("All", "All sources"),
    ("Draper+Devign (named C/C++)", "Draper + Devign"),
    ("Draper", "  Draper"),
    ("Devign", "  Devign"),
    ("LVDAndro, balanced", "LVDAndro, balanced"),
    ("LVDAndro, unbalanced", "LVDAndro, unbalanced"),
]
# Panels for the paired-accuracy figure.
PANELS = [
    ("Draper", "Draper (C/C++)"),
    ("Devign", "Devign (C)"),
    ("LVDAndro, balanced", "LVDAndro, balanced"),
    ("LVDAndro, unbalanced", "LVDAndro, unbalanced"),
]
XLIM = (-2.0, 2.6)


def gap_figure(d, out):
    summary, pairs, sizes = d["summary"], d["pairs"], d["subsets"]
    fig, ax = plt.subplots(figsize=(5.0, 5.4))
    dodge = {"CodeBERT": 0.26, "GraphCodeBERT": 0.0, "UniXcoder": -0.26}

    yt, yl = [], []
    for r, (key, label) in enumerate(GAP_ROWS):
        y0 = -r
        if r % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="#f4f4f4", lw=0, zorder=0)
        for bb in BACKBONES:
            y = y0 + dodge[bb]
            s = summary[bb][key]
            c = COLOR[bb]
            for p in pairs[bb][key]:
                ax.plot(p["delta"], y, MARKER[bb], ms=4, mfc="white", mec=c, mew=1.0, zorder=3)
            lo, hi = s["ci_low"], s["ci_high"]
            lo_c, hi_c = max(lo, XLIM[0] + 0.08), min(hi, XLIM[1] - 0.08)
            ax.plot([lo_c, hi_c], [y, y], color=c, lw=2, zorder=2, solid_capstyle="butt")
            for v, vc, sgn in ((lo, lo_c, -1), (hi, hi_c, 1)):
                if v != vc:  # interval runs off the axis: arrowhead, true bound as text
                    ax.annotate("", xy=(vc + sgn * 0.07, y), xytext=(vc - sgn * 0.05, y),
                                arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, mutation_scale=9))
                    ax.text(vc - sgn * 0.02, y + 0.09, f"{v:+.1f}", color=MUTED, fontsize=7.5,
                            ha="right" if sgn > 0 else "left", va="bottom")
                else:
                    ax.plot([vc, vc], [y - 0.08, y + 0.08], color=c, lw=1.5, zorder=2)
            ax.plot(s["mean"], y, MARKER[bb], ms=8, color=c, mec="white", mew=0.8, zorder=4)
            if s["p"] < 0.05:
                ax.text(hi_c + 0.07, y - 0.02, "*", color=INK, fontsize=12, va="center", ha="left")
        yt.append(y0)
        yl.append(f"{label}\n  n = {sizes[key]:,}" if not label.startswith("  ")
                  else f"{label}\n    n = {sizes[key]:,}")

    ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=9.5, color=INK)
    for t, (_, label) in zip(ax.get_yticklabels(), GAP_ROWS):
        t.set_ha("left")
        if not label.startswith("  "):
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=118)
    ax.set_ylim(-len(GAP_ROWS) + 0.5, 0.5)
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.tick_params(axis="x", labelsize=9.5, colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.set_xlabel("Text-only minus DFG-aware accuracy (points)", color=INK)
    ax.text(0.02, 1.01, "← DFG-aware better", transform=ax.transAxes, fontsize=9,
            color=MUTED, va="bottom")
    ax.text(0.98, 1.01, "text-only better →", transform=ax.transAxes, fontsize=9,
            color=MUTED, va="bottom", ha="right")

    handles = [Line2D([], [], ls="-", lw=2, marker=MARKER[b], ms=8, color=COLOR[b], mec="white",
                      label=f"{b}, mean ± 95% CI") for b in BACKBONES]
    handles.append(Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=MUTED,
                          label="single seed (open)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.36, -0.12), ncol=2,
              fontsize=8.5, frameon=False, columnspacing=1.0, handlelength=1.8,
              labelcolor=INK)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def paired_figure(d, out):
    pairs = d["pairs"]
    fig, axes = plt.subplots(2, 2, figsize=(5.2, 4.9))
    for ax, (key, title) in zip(axes.flat, PANELS):
        lo, hi = 101.0, -1.0
        for i, bb in enumerate(BACKBONES):
            c = COLOR[bb]
            xt, xd = i - 0.18, i + 0.18
            runs = pairs[bb][key]
            for p in runs:
                ax.plot([xt, xd], [p["text"], p["dfg"]], color=c, lw=0.9, alpha=0.5, zorder=2)
                ax.plot([xt, xd], [p["text"], p["dfg"]], MARKER[bb], ls="none", ms=3.5,
                        mfc="white", mec=c, mew=0.9, zorder=3)
                lo, hi = min(lo, p["text"], p["dfg"]), max(hi, p["text"], p["dfg"])
            mt = sum(p["text"] for p in runs) / len(runs)
            md = sum(p["dfg"] for p in runs) / len(runs)
            ax.plot([xt, xd], [mt, md], color=c, lw=2.4, zorder=4)
            ax.plot([xt, xd], [mt, md], MARKER[bb], ls="none", ms=7.5, color=c, mec="white",
                    mew=0.8, zorder=5)
        pad = max(0.2, 0.15 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(-0.55, 2.55)
        ax.set_xticks([x for i in range(3) for x in (i - 0.18, i + 0.18)])
        ax.set_xticklabels(["T", "D"] * 3, fontsize=8.5, color=MUTED)
        ax.tick_params(axis="x", length=0, pad=2)
        for i, bb in enumerate(BACKBONES):
            ax.text(i, -0.13, SHORT[bb], transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=9, color=INK)
        ax.set_title(f"{title}\nn = {d['subsets'][key]:,}", fontsize=9.5, color=INK)
        ax.tick_params(axis="y", labelsize=8.5, colors=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#999999")
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy (%)", fontsize=9.5, color=INK)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    handles = [Line2D([], [], ls="-", lw=2.4, marker=MARKER[b], ms=7.5, color=COLOR[b],
                      mec="white", label=b) for b in BACKBONES]
    handles.append(Line2D([], [], ls="-", lw=0.9, marker="o", ms=3.5, mfc="white", mec=MUTED,
                          color=MUTED, alpha=0.7, label="single seed"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4,
               fontsize=8.5, frameon=False, columnspacing=1.0, handlelength=1.8)
    fig.text(0.5, -0.095, "T = text-only, D = DFG-aware. Thick lines join the means;"
             " thin lines join the two runs of one seed.",
             ha="center", fontsize=8.5, color=MUTED)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out-gap", required=True)
    ap.add_argument("--out-paired", required=True)
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 10.5, "pdf.fonttype": 42})
    d = json.load(open(args.json, encoding="utf-8"))
    gap_figure(d, args.out_gap)
    paired_figure(d, args.out_paired)


if __name__ == "__main__":
    main()
