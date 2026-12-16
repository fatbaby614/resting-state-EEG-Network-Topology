"""Draw figures for the revision from authorized feature tables. Keep outputs local."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib import colors as mcolors

from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve, auc

BLUE, RED, GREY = "#175b80", "#ac492c", "#506578"
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
REGIONS = ["frontal", "central", "temporal", "parietal", "occipital"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)


def save(fig, out, name, dpi):
    fig.savefig(out / (name + ".pdf"), facecolor="white")
    fig.savefig(out / (name + ".png"), dpi=dpi, facecolor="white")
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(letter.lower() + "   " + title, loc="left", fontsize=9, pad=7)


def diagram(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def fig1(t, out):
    fig, axs = plt.subplots(2, 2, figsize=(6.35, 4.15))
    fig.subplots_adjust(
        left=0.095, right=0.97, bottom=0.10, top=0.92, hspace=0.60, wspace=0.33
    )
    a, b, c, d = axs.flat
    counts = pd.read_csv(t / "age_band_summary_primary.csv")
    bars = a.bar(
        counts.age_band.str.replace("-", "–"), counts.n, color=BLUE, width=0.72
    )
    a.bar_label(bars, fontsize=7, padding=1)
    a.set(ylabel="Participants", xlabel="Age group (years)", ylim=(0, 800))
    panel(a, "A", "Primary cohort (n = 1,957)")
    diagram(b)
    panel(b, "B", "Sensor network per band")
    lines = [
        "129 physical channels, including Cz",
        "128 analyzed scalp channels",
        "Window covariances → pooled correlations",
        "Top 20% of pairs by |r| → weighted graph",
    ]
    for j, s in enumerate(lines):
        y = 0.90 - j * 0.245
        b.text(0.025, y, s, va="center", fontsize=7.3)
        if j < 3:
            b.annotate(
                "",
                (0.06, y - 0.17),
                (0.06, y - 0.07),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=BLUE),
            )
    panel(c, "C", "Cross-sectional fit and deviation")
    c.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="log(age)",
        ylabel="log(index)",
        xticks=[],
        yticks=[],
    )
    c.plot([0.08, 0.93], [0.82, 0.22], color=BLUE, lw=1.7)
    c.plot([0.54, 0.54], [0.495, 0.81], color=RED, ls="--", lw=1.2)
    c.scatter([0.54], [0.81], s=18, color=RED)
    c.text(0.58, 0.67, "IAD", color=RED)
    c.text(0.10, 0.18, "Slope = α", color=BLUE)
    panel(d, "D", "Regional electrode groups")
    d.barh(np.arange(5), [42, 23, 12, 19, 32], color=BLUE, height=0.61)
    d.set(
        yticks=np.arange(5),
        yticklabels=[r.title() for r in REGIONS],
        xlabel="Analyzed channels",
        xlim=(0, 48),
    )
    d.invert_yaxis()
    for j, n in enumerate([42, 23, 12, 19, 32]):
        d.text(n + 1, j, str(n), va="center", fontsize=7)
    save(fig, out, "Fig1", 1200)


def fit(ax, x, y, expected, logx=True):
    lx, ly = np.log(x), np.log(y)
    f = stats.linregress(lx, ly)
    assert len(x) == len(y) == 1957 and np.isfinite(ly).all()
    assert np.isclose(f.slope, expected, rtol=1e-8)
    grid = np.linspace(lx.min(), lx.max(), 200)
    pred = f.intercept + f.slope * grid
    resid = ly - (f.intercept + f.slope * lx)
    sd = np.sqrt(np.sum(resid**2) / (len(x) - 2))
    half = (
        stats.t.ppf(0.975, len(x) - 2)
        * sd
        * np.sqrt(1 / len(x) + (grid - lx.mean()) ** 2 / np.sum((lx - lx.mean()) ** 2))
    )
    dots = ax.scatter(x, y, s=5, linewidths=0, alpha=0.24, color=GREY, rasterized=True)
    ax.fill_between(
        np.exp(grid),
        np.exp(pred - half),
        np.exp(pred + half),
        color=RED,
        alpha=0.25,
        lw=0,
    )
    ax.plot(np.exp(grid), np.exp(pred), color=RED, lw=1.6)
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(x=0.045, y=0.065)
    ax.xaxis.set_major_locator(FixedLocator([5, 7, 10, 14, 20]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Age (years)")
    xx, yy = ax.get_xlim(), ax.get_ylim()
    assert (
        len(dots.get_offsets()) == len(x)
        and xx[0] <= x.min() <= x.max() <= xx[1]
        and yy[0] <= y.min() <= y.max() <= yy[1]
    )
    return dict(n=len(x), slope=f.slope, r2=f.rvalue**2, ymin=min(y), ymax=max(y))


def fig2(t, out, data, expected):
    fig, axs = plt.subplots(2, 2, figsize=(6.35, 4.8))
    fig.subplots_adjust(
        left=0.115, right=0.985, bottom=0.1, top=0.93, wspace=0.32, hspace=0.58
    )
    check = {}
    for ax, letter, (band, metric) in zip(
        axs.flat,
        "ABCD",
        [
            ("delta", "global_efficiency"),
            ("theta", "global_efficiency"),
            ("delta", "small_worldness"),
            ("theta", "small_worldness"),
        ],
    ):
        label = (
            "Global efficiency" if metric == "global_efficiency" else "Small-worldness"
        )
        panel(ax, letter, band.title() + " " + label.lower())
        ax.set_ylabel(label)
        val = fit(
            ax,
            data.age.to_numpy(),
            data[band + "__" + metric].to_numpy(),
            expected.loc[(band, metric), "alpha"],
        )
        ax.text(
            0.97,
            0.95,
            f"α = {val['slope']:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.7,
        )
        check[letter] = val
    (out / "Fig2_diagnostics.json").write_text(json.dumps(check, indent=2))
    save(fig, out, "Fig2", 800)


def fig3(t, out, data, expected):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.35, 2.8))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.20, top=0.88, wspace=0.36)
    x = data.age.to_numpy()
    y = data.theta__global_efficiency.to_numpy()
    fit(a, x, y, expected.loc[("theta", "global_efficiency"), "alpha"], logx=False)
    for lo in np.arange(5, 22, 2):
        k = (x >= lo) & (x < lo + 2)
        if k.sum() < 2:
            continue
        half = stats.t.ppf(0.975, k.sum() - 1) * stats.sem(y[k])
        a.errorbar(
            x[k].mean(), y[k].mean(), yerr=half, fmt="o", color=BLUE, ms=3, capsize=2
        )
    panel(a, "A", "Theta global efficiency")
    a.set_ylabel("Global efficiency")
    clinical = pd.read_csv(t / "iad_primary.csv").dropna(subset=["externalizing"])
    gold = pd.read_csv(t / "roc_primary.csv").set_index("col")
    for band, color, style in zip(
        BANDS,
        ["#186485", "#a54529", "#52834c", "#7d5192", "#4f5262"],
        ["-", "--", "-.", ":", "-"],
    ):
        col = band + "__global_efficiency__iad"
        g = clinical.dropna(subset=[col])
        labels = g.externalizing.to_numpy() > 1
        assert len(g) == 1939 and labels.sum() == 211
        fpr, tpr, _ = roc_curve(labels, g[col])
        assert abs(auc(fpr, tpr) - gold.loc[col, "auc"]) < 0.00006
        b.plot(fpr, tpr, label=band.title(), lw=1.05, color=color, ls=style)
    b.plot([0, 1], [0, 1], ls="--", lw=0.6, color="black")
    panel(b, "B", "Externalizing cutoff > 1.0")
    b.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        aspect="equal",
    )
    b.legend(
        loc="lower right",
        fontsize=6,
        frameon=False,
        labelspacing=0.13,
        handlelength=1.5,
    )
    save(fig, out, "Fig3", 800)


def fig5(out, source):
    frame = pd.read_csv(source)
    fig, axs = plt.subplots(1, 2, figsize=(6.35, 2.95), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.26, top=0.87, wspace=0.14)
    for ax, letter, band in zip(axs, "AB", ["gamma", "alpha"]):
        panel(ax, letter, band.title())
        ax.axvline(0, color=".55", lw=0.8, ls="--")
        for j, region in enumerate(REGIONS):
            for metric, mark, dy, color in [
                ("global_efficiency", "o", -0.15, BLUE),
                ("small_worldness", "s", 0.15, RED),
            ]:
                v = frame.query(
                    "band==@band and lobe==@region and metric==@metric"
                ).iloc[0]
                ax.errorbar(
                    v.alpha,
                    j + dy,
                    xerr=[[v.alpha - v.alpha_lo], [v.alpha_hi - v.alpha]],
                    fmt=mark,
                    color=color,
                    mfc=color if v.q_fdr < 0.05 else "white",
                    ms=4,
                    capsize=2,
                    lw=1,
                )
        ax.set(
            xlabel="Age slope α (95% CI)",
            yticks=range(5),
            yticklabels=[r.title() for r in REGIONS],
        )
    axs[0].set_ylim(4.6, -0.6)
    fig.legend(
        [
            plt.Line2D([], [], color=BLUE, marker="o", lw=1),
            plt.Line2D([], [], color=RED, marker="s", lw=1),
        ],
        ["Global efficiency", "Small-worldness"],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    save(fig, out, "Fig5", 1200)


def smallgraph(ax, points, edges, colors=None, highlight=()):
    for i, j in edges:
        p, q = points[i], points[j]
        ax.plot(
            [p[0], q[0]],
            [p[1], q[1]],
            color=RED if (i, j) in highlight else GREY,
            lw=1.3,
            zorder=1,
        )
    for i, (x, y) in enumerate(points):
        ax.plot(
            x,
            y,
            "o",
            ms=6,
            mec="white",
            mew=0.6,
            mfc=colors[i] if colors else BLUE,
            zorder=2,
        )


def figs1(out):
    fig, axs = plt.subplots(2, 3, figsize=(6.36, 3.9))
    fig.subplots_adjust(
        left=0.035, right=0.985, bottom=0.025, top=0.92, wspace=0.16, hspace=0.35
    )
    for ax in axs.flat:
        diagram(ax)
    a, b, c, d, e, note = axs.flat
    panel(a, "A", "Graph construction")
    for j, s in enumerate(
        ["Window covariances", "Log-Euclidean mean", "Correlations", "Top 20% by |r|"]
    ):
        y = 0.86 - 0.22 * j
        a.text(0.49, y, s, va="center", ha="center", fontsize=7.1)
        if j < 3:
            a.annotate(
                "",
                (0.5, y - 0.17),
                (0.5, y - 0.058),
                arrowprops=dict(arrowstyle="->", lw=0.8),
            )
    panel(b, "B", "Global efficiency")
    smallgraph(
        b,
        [(0.1, 0.66), (0.4, 0.82), (0.67, 0.58), (0.9, 0.82), (0.84, 0.22)],
        [(0, 1), (1, 2), (2, 3)],
        highlight=[(0, 1), (1, 2)],
    )
    b.text(0.0, 0.01, "Mean inverse path length\nover reachable pairs", fontsize=7)
    panel(c, "C", "Local efficiency")
    smallgraph(
        c,
        [(0.48, 0.57), (0.18, 0.70), (0.61, 0.85), (0.8, 0.42), (0.22, 0.30)],
        [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3)],
        colors=[RED, BLUE, BLUE, BLUE, BLUE],
        highlight=[(1, 2), (2, 3)],
    )
    c.text(0, 0.01, "Evaluate paths in each\neligible neighborhood", fontsize=7)
    panel(d, "D", "Modularity")
    smallgraph(
        d,
        [
            (0.10, 0.65),
            (0.30, 0.83),
            (0.36, 0.49),
            (0.64, 0.67),
            (0.85, 0.83),
            (0.9, 0.48),
        ],
        [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (3, 5), (4, 5)],
        colors=[BLUE] * 3 + [RED] * 3,
    )
    d.text(0.0, 0.01, "Colors denote communities\nin the weighted graph", fontsize=7)
    panel(e, "E", "Small-worldness")
    pts = [
        (0.12, 0.5),
        (0.29, 0.87),
        (0.75, 0.87),
        (0.9, 0.5),
        (0.71, 0.26),
        (0.28, 0.26),
    ]
    smallgraph(
        e,
        pts,
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (0, 3), (1, 4)],
        highlight=[(0, 3), (1, 4)],
    )
    e.text(0, 0.01, "Compare C and L with\ndegree-preserving nulls", fontsize=7)
    note.text(
        0.04,
        0.63,
        r"$\sigma=\frac{C/C_{\mathrm{rand}}}{L/L_{\mathrm{rand}}}$",
        fontsize=13,
        color=BLUE,
    )
    note.text(0.08, 0.22, "C  clustering\nL  path length", fontsize=7.5)
    save(fig, out, "FigS1", 1200)


LOBES = {
    "frontal": [
        (-0.66, 0.40),
        (-0.42, 0.70),
        (0.0, 0.80),
        (0.42, 0.70),
        (0.66, 0.40),
        (0.58, 0.14),
        (0.30, 0.10),
        (-0.30, 0.10),
        (-0.58, 0.14),
    ],
    "central": [
        (-0.58, 0.14),
        (-0.30, 0.10),
        (0.30, 0.10),
        (0.58, 0.14),
        (0.60, -0.10),
        (0.30, -0.16),
        (-0.30, -0.16),
        (-0.60, -0.10),
    ],
    "temporal_l": [
        (-0.68, 0.38),
        (-0.58, 0.14),
        (-0.60, -0.10),
        (-0.58, -0.48),
        (-0.79, -0.39),
        (-0.90, -0.02),
        (-0.81, 0.32),
    ],
    "temporal_r": [
        (0.68, 0.38),
        (0.58, 0.14),
        (0.60, -0.10),
        (0.58, -0.48),
        (0.79, -0.39),
        (0.90, -0.02),
        (0.81, 0.32),
    ],
    "parietal": [
        (-0.60, -0.10),
        (-0.30, -0.16),
        (0.30, -0.16),
        (0.60, -0.10),
        (0.52, -0.50),
        (0.28, -0.56),
        (-0.28, -0.56),
        (-0.52, -0.50),
    ],
    "occipital": [
        (-0.52, -0.50),
        (-0.28, -0.56),
        (0.28, -0.56),
        (0.52, -0.50),
        (0.42, -0.74),
        (0.15, -0.80),
        (-0.15, -0.80),
        (-0.42, -0.74),
    ],
}
CENTROIDS = {
    "frontal": (0.0, 0.36),
    "central": (0.0, -0.03),
    "temporal_l": (-0.715, -0.035),
    "temporal_r": (0.715, -0.035),
    "parietal": (0.0, -0.35),
    "occipital": (0.0, -0.66),
}

# One shared diverging scale, centered at zero. The sided ranges differ.
CMAP = mcolors.LinearSegmentedColormap.from_list(
    "slope",
    ["#08477c", "#3f8abe", "#bfdceb", "#f8f8f6", "#f6d1b5", "#dc8050", "#aa3d16"],
)
NORM = mcolors.TwoSlopeNorm(vmin=-0.9, vcenter=0.0, vmax=0.2)


def _text_color(rgb):
    r, g, b = rgb[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < 0.49 else "black"


def draw_lobe_head(ax, alpha_by_lobe, sig_by_lobe):
    head = Circle((0, 0), 1.0, fc="0.96", ec="none", zorder=0)
    ax.add_patch(head)
    for name, verts in LOBES.items():
        lobe = "temporal" if name.startswith("temporal") else name
        a = alpha_by_lobe[lobe]
        poly = Polygon(
            verts, closed=True, fc=CMAP(NORM(a)), ec="white", lw=0.7, zorder=2
        )
        ax.add_patch(poly)
        poly.set_clip_path(head)
    ax.add_patch(Circle((0, 0), 1.0, fc="none", ec="0.25", lw=0.8, zorder=4))
    ax.add_patch(
        Polygon(
            [(-0.11, 0.95), (0.11, 0.95), (0.0, 1.10)],
            closed=True,
            fc="0.96",
            ec="0.25",
            lw=1.0,
            zorder=4,
        )
    )
    for name, (x, y) in CENTROIDS.items():
        lobe = "temporal" if name.startswith("temporal") else name
        a = alpha_by_lobe[lobe]
        rot = 90 if name.startswith("temporal") else 0
        ax.text(
            x,
            y,
            f"{a:.2f}",
            ha="center",
            va="center",
            fontsize=6.95,
            zorder=5,
            rotation=rot,
            fontweight="bold" if sig_by_lobe.get(lobe, False) else "normal",
            color=_text_color(CMAP(NORM(a))),
        )
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.02, 1.12)
    ax.set_aspect("equal")
    ax.axis("off")


def fig4(t, out):
    """Plot the primary density fits with the stored pointwise intervals."""
    frame = pd.read_csv(t / "tae_density_sweep_primary.csv")
    assert len(frame) == 20 and (frame.q_fdr < 0.05).all()
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.55), sharex=True)
    fig.subplots_adjust(left=0.106, right=0.98, top=0.835, bottom=0.22, wspace=0.33)
    for ax, metric, letter, title in zip(
        axes,
        ["global_efficiency", "small_worldness"],
        "ab",
        ["Global efficiency", "Small-worldness"],
    ):
        panel(ax, letter, title)
        for band, color, symbol in [("delta", BLUE, "o"), ("theta", RED, "s")]:
            d = frame.loc[(frame.band == band) & (frame.metric == metric)].sort_values(
                "density"
            )
            x = d.density.to_numpy() * 100
            np.testing.assert_allclose(x, [10, 15, 20, 25, 30])
            assert d.alpha_lo.min() > -1.09 and d.alpha_hi.max() < -0.29
            assert (d.alpha_lo < d.alpha).all() and (d.alpha < d.alpha_hi).all()
            ax.fill_between(
                x,
                d.alpha_lo.to_numpy(),
                d.alpha_hi.to_numpy(),
                color=color,
                alpha=0.16,
                linewidth=0,
            )
            ax.plot(
                x,
                d.alpha.to_numpy(),
                marker=symbol,
                color=color,
                label=band.title(),
                lw=1.2,
                ms=3.9,
            )
        ax.set(
            xticks=[10, 15, 20, 25, 30], xlabel="Graph density (%)", ylim=(-1.09, -0.29)
        )
        ax.set_yticks([-0.4, -0.6, -0.8, -1.0])
        ax.tick_params(length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7ea", linewidth=0.6)
    axes[0].set_ylabel(r"Age slope $\alpha$")
    axes[0].legend(ncol=2, loc="lower left", fontsize=7.4, frameon=False)
    save(fig, out, "Fig4", 1200)


def fig6(out, source):
    """Both temporal polygons represent the single pooled temporal group."""
    data = pd.read_csv(source)
    assert len(data) == 50 and data.q_fdr.lt(0.05).sum() == 44
    assert data.alpha.between(NORM.vmin, NORM.vmax).all()
    fig = plt.figure(figsize=(6.35, 3.25))
    grid = fig.add_gridspec(
        2, 5, left=0.058, right=0.99, bottom=0.20, top=0.897, hspace=0.14, wspace=0.04
    )
    for i, metric in enumerate(("global_efficiency", "small_worldness")):
        for k, band in enumerate(BANDS):
            d = data.loc[(data.band == band) & (data.metric == metric)].set_index(
                "lobe"
            )
            assert len(d) == 5 and set(d.index) == set(REGIONS)
            ax = fig.add_subplot(grid[i, k])
            draw_lobe_head(ax, d.alpha.to_dict(), (d.q_fdr < 0.05).to_dict())
            if i == 0:
                ax.set_title(band.title(), fontsize=8.4, pad=3)
            if k == 0:
                ax.text(
                    -0.17,
                    0.5,
                    ("Global efficiency", "Small-worldness")[i],
                    rotation=90,
                    fontsize=7.8,
                    weight="bold",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
    bar = fig.add_axes([0.342, 0.113, 0.36, 0.030])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=NORM, cmap=CMAP),
        cax=bar,
        orientation="horizontal",
        ticks=[-0.9, -0.45, 0, 0.1, 0.2],
    )
    cb.ax.set_xticklabels(["−0.90", "−0.45", "0", "+0.10", "+0.20"])
    cb.ax.tick_params(labelsize=7, length=2, pad=2)
    cb.outline.set_visible(False)
    fig.text(
        0.522, 0.011, r"Age slope $\alpha$", fontsize=7.6, ha="center", va="bottom"
    )
    save(fig, out, "Fig6", 1200)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--tables", required=True, type=Path)
    arg.add_argument("--out", required=True, type=Path)
    arg.add_argument(
        "--legacy-fig1",
        action="store_true",
        help="Also draw the historical age chart, which is not the current Fig. 1.",
    )
    args = arg.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.tables / "subjects_features_primary.csv")
    expected = (
        pd.read_csv(
            Path(__file__).resolve().parents[1]
            / "results"
            / "revision"
            / "global_summary.csv"
        )
        .query("group == 'primary'")
        .set_index(["band", "metric"])
    )
    if args.legacy_fig1:
        fig1(args.tables, args.out)
    fig2(args.tables, args.out, data, expected)
    fig3(args.tables, args.out, data, expected)
    fig4(args.tables, args.out)
    fig5(
        args.out,
        Path(__file__).resolve().parents[1]
        / "results"
        / "revision"
        / "lobe_summary.csv",
    )
    fig6(
        args.out,
        Path(__file__).resolve().parents[1] / "results/revision/lobe_summary.csv",
    )
    figs1(args.out)


if __name__ == "__main__":
    main()
