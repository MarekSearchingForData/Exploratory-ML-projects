"""L2 chart: accuracy against tokens the queen reads, baseline included.

  python -m swarmlab.chart_l2
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import ROOT

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#666666", "#191919", "#666666", "#e6e6e6"
NAMES = {"top1": "1 paragraph", "top2": "2 paragraphs", "top3": "3 paragraphs",
         "two_round": "2 paragraphs,\ntwo query rounds", "whole_document": "Whole document\n(baseline)"}
PANELS = {"single_fact": "Single-fact questions", "two_hop": "Two-hop questions", "all": "All questions"}


def main() -> None:
    l2 = pd.read_csv(ROOT / "results" / "L2" / "summary.csv")
    l0 = pd.read_csv(ROOT / "results" / "L0" / "summary.csv").assign(variant="whole_document")
    s = pd.concat([l2, l0])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (qtype, title) in zip(axes, PANELS.items()):
        g = s[s["type"] == qtype]
        for _, r in g.iterrows():
            base = r["variant"] == "whole_document"
            ax.scatter(r["tokens_read_by_queen"], r["answer_accuracy"], s=70,
                       color=GRAY if base else BLUE, edgecolor="white", linewidth=1.5, zorder=3)
            below = r["variant"] in ("two_round",)
            ax.annotate(f"{NAMES[r['variant']]}\n{r['answer_accuracy']:.0%}",
                        (r["tokens_read_by_queen"], r["answer_accuracy"]),
                        xytext=(0, -12 if below else 9), textcoords="offset points",
                        ha="right" if base else "center", va="top" if below else "bottom",
                        fontsize=8.5, color=INK)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(0, s["tokens_read_by_queen"].max() * 1.08)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Tokens read by queen, per question", fontsize=9, color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Answer accuracy", fontsize=9, color=MUTED)
    fig.suptitle("L2 vector ants: accuracy against queen reading load, test split (n=100)",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT / "results" / "L2" / "chart.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
