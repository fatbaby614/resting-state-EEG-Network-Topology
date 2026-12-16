"""Recreate Supplementary Fig. S2 from group-level contrasts with no private inputs."""

from pathlib import Path
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd

repo = Path(__file__).resolve().parents[2]


def draw(csv, dest):
    df = pd.read_csv(csv)
    order = ["delta", "theta", "alpha", "beta", "gamma"]
    metrics = ["global_efficiency", "local_efficiency", "modularity", "small_worldness"]
    labels = ["Global efficiency", "Local efficiency", "Modularity", "Small-worldness"]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8.3, "pdf.fonttype": 42}
    )
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.85), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.090, right=0.992, top=0.865, bottom=0.292, wspace=0.165)
    guides = [
        ("lower", "#156A82", "o", "Reduced diagonal term"),
        ("omit", "#B74C26", "s", "No added diagonal term"),
    ]
    y = np.arange(5)
    for i, (ax, metric, title) in enumerate(zip(axes, metrics, labels)):
        rows = df[df.metric == metric].set_index("band").loc[order]
        for k in (0, 2, 4):
            ax.axhspan(k - 0.5, k + 0.5, color="#F0F4F6", zorder=0, lw=0)
        ax.axvline(0, lw=0.85, ls=(0, (2.5, 2)), color="#647079", zorder=1)
        for delta, (setting, color, marker, label) in zip([-0.145, 0.145], guides):
            xx = rows[setting + "_change"].to_numpy()
            lo = rows[setting + "_lo"].to_numpy()
            hi = rows[setting + "_hi"].to_numpy()
            assert np.all(lo > -0.43) and np.all(hi < 1.28)
            sig = rows[setting + "_q"].to_numpy() < 0.05
            ax.errorbar(
                xx,
                y + delta,
                xerr=np.vstack((xx - lo, hi - xx)),
                ecolor=color,
                fmt="none",
                elinewidth=1.05,
                capthick=0.95,
                capsize=1.85,
                zorder=2,
            )
            ax.scatter(
                xx,
                y + delta,
                c=[color if a else "white" for a in sig],
                s=15.8,
                edgecolors=color,
                marker=marker,
                linewidths=1.05,
                zorder=3,
            )
        ax.set_xlim(-0.43, 1.28)
        ax.set_ylim(4.5, -0.5)
        ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1.0]))
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks(y, [z.capitalize() for z in order])
        ax.set_title(
            chr(97 + i) + "  " + title,
            fontsize=8.4,
            loc="left",
            weight="bold",
            color="#1A3445",
            pad=6,
        )
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=2.5, pad=2)
        for key in ["left", "right", "top"]:
            ax.spines[key].set_visible(False)
        ax.spines["bottom"].set_color("#74818B")
    fig.text(
        0.54,
        0.143,
        "Change in age slope (alternative − baseline)",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=col, lw=1, marker=ma, markersize=4.5, label=la)
            for s, col, ma, la in guides
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, -0.008),
        ncol=2,
        frameon=False,
        fontsize=8.1,
        columnspacing=2,
    )
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / "FigS2.png", dpi=1000, facecolor="white")
    fig.savefig(dest / "FigS2.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--csv", type=Path, default=repo / "results/v36/diagonal_sensitivity.csv"
    )
    a = parser.parse_args()
    draw(a.csv, a.out)
