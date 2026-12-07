"""Chart for a results folder: accuracy and queen tokens by question type.

  python -m swarmlab.chart L0
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import ROOT

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
LABELS = {"single_fact": "Single-fact", "two_hop": "Two-hop", "all": "All"}


def main(experiment: str) -> None:
    d = ROOT / "results" / experiment
    s = pd.read_csv(d / "summary.csv").set_index("type").loc[list(LABELS)]
    panels = [
        ("answer_accuracy", "Answer accuracy", lambda v: f"{v:.0%}", (0, 1)),
        ("tokens_read_by_queen", "Tokens read by queen, per question", lambda v: f"{v:,.0f}", None),
        ("total_compute_seconds", "Compute seconds per question", lambda v: f"{v:.1f}", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (col, title, fmt, ylim) in zip(axes, panels):
        bars = ax.bar([LABELS[t] for t in s.index], s[col], width=0.5, color=BLUE)
        ax.bar_label(bars, labels=[fmt(v) for v in s[col]], padding=3, color=INK, fontsize=10)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_ylim(ylim or (0, s[col].max() * 1.18))
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    n = int(s.loc["all", "n"])
    fig.suptitle(f"{experiment} whole-document baseline, test split (n={n})",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(d / "chart.png", dpi=200, facecolor="white")
    print(d / "chart.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "L0")
