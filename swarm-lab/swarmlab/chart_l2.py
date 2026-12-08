"""L2 chart: accuracy against tokens the queen reads, baseline included.

  python -m swarmlab.chart_l2
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import ROOT

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#666666", "#191919", "#666666", "#e6e6e6"
NAMES = {"whole_document": "Whole document (baseline)", "top1": "1 pulled paragraph",
         "top2": "2 pulled paragraphs", "top3": "3 pulled paragraphs",
         "two_round": "2 paragraphs, two query rounds"}
PANELS = {"single_fact": "Single-fact questions", "two_hop": "Two-hop questions", "all": "All questions"}


def main() -> None:
    l2 = pd.read_csv(ROOT / "results" / "L2" / "summary.csv")
    l0 = pd.read_csv(ROOT / "results" / "L0" / "summary.csv").assign(variant="whole_document")
    s = pd.concat([l0, l2])
    order = list(NAMES)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (qtype, title) in zip(axes, PANELS.items()):
        g = s[s["type"] == qtype].set_index("variant").loc[order]
        bars = ax.barh([NAMES[v] for v in order], g["answer_accuracy"], height=0.55,
                       color=[GRAY if v == "whole_document" else BLUE for v in order])
        ax.bar_label(bars, padding=4, fontsize=9, color=INK,
                     labels=[f"{a:.0%}  ·  {t:,.0f} tokens read"
                             for a, t in zip(g["answer_accuracy"], g["tokens_read_by_queen"])])
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Answer accuracy", fontsize=9, color=MUTED)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.tick_params(axis="y", colors=INK)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("L2 vector ants: accuracy and queen reading load, test split (n=100)",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT / "results" / "L2" / "chart.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
