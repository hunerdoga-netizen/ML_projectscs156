"""Plotting helpers for the notebook (all hidden in the PDF, see Appendix A)."""

import matplotlib.pyplot as plt
import numpy as np

from .config import FIGS

DPI = 200
INK, MUTED = "#191919", "#666666"
GOOD_COLOR, ARCH_COLOR, SLOUCH_COLOR = "#257de0", "#f47230", "#00b894"
SOURCE_COLOR = {
    "angles": "#257de0",
    "skeleton PCA": "#f47230",
    "ResNet PCA": "#ee7fac",
    "CLIP": "#00b894",
}
GROUP_COLOR = {  # one colour per family of conditions
    "reused": "#9aa5b1",
    "heuristic": "#f2a600",
    "boosted": "#f47230",
    "clip": "#00b894",
}
SPLIT_LABEL = {
    "LOVO": "Leave-one-\nvideo-out",
    "sweater→tight": "Sweater→\ntight",
    "tight→sweater": "Tight→\nsweater",
    "A→B": "Instructor\nA→B",
    "B→A": "Instructor\nB→A",
}


def style():
    """Clean, recessive matplotlib style."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": "#bbbbbb",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e8e8e8",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "figure.dpi": 110,
        }
    )


style()


def save(fig, name):
    """Save a figure into figures/ and close it."""
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def lean_histogram(lean, labels, name):
    """Histogram of the signed trunk lean for each posture class."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    bins = np.arange(-20, 40, 2)
    for cls, text, color in [
        (0, "good", GOOD_COLOR),
        (1, "arch", ARCH_COLOR),
        (2, "slouch", SLOUCH_COLOR),
    ]:
        ax.hist(
            lean[labels == cls],
            bins=bins,
            alpha=0.55,
            color=color,
            density=True,
            label=f"{text} (n={np.sum(labels == cls)})",
        )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("signed trunk lean (degrees, + = forward)")
    ax.set_ylabel("share of frames")
    ax.legend(frameon=False)
    save(fig, name)


def threshold_figure(angle, labels, lines, name):
    """Hip-angle histograms (good vs arch) with threshold lines.

    `lines` is a list of (text, degrees, colour, linestyle).
    """
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bins = np.arange(100, 182, 2)
    for cls, text, color in [(0, "good", GOOD_COLOR), (1, "arch", ARCH_COLOR)]:
        ax.hist(
            angle[labels == cls],
            bins=bins,
            alpha=0.5,
            color=color,
            density=True,
            label=text,
        )
    for text, degrees, color, linestyle in lines:
        ax.axvline(
            degrees,
            color=color,
            ls=linestyle,
            lw=2,
            label=f"{text} = {degrees:.1f}°",
        )
    ax.set_xlabel("hip angle (degrees)")
    ax.set_ylabel("share of frames")
    ax.legend(frameon=False, fontsize=8)
    save(fig, name)


def f1_bar_chart(results, conds, groups, splits, name, title):
    """Grouped bars of macro F1 with 95% CI error bars, one group per split."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    width = 0.8 / len(conds)
    for k, cond in enumerate(conds):
        f1 = np.array([results[(cond, s)]["macro_f1"] for s in splits])
        lo = np.array([results[(cond, s)]["f1_lo"] for s in splits])
        hi = np.array([results[(cond, s)]["f1_hi"] for s in splits])
        x = np.arange(len(splits)) + (k - len(conds) / 2 + 0.5) * width
        ax.bar(
            x,
            f1,
            width * 0.92,
            color=GROUP_COLOR[groups[cond]],
            alpha=0.45 + 0.55 * (k % 2),
            label=cond.split(" ")[0],
        )
        ax.errorbar(
            x,
            f1,
            yerr=[f1 - lo, hi - f1],
            fmt="none",
            ecolor=INK,
            lw=0.8,
            capsize=1.5,
        )
    base = [results[(conds[0], s)]["baseline_f1"] for s in splits]
    ax.scatter(
        np.arange(len(splits)),
        base,
        marker="_",
        s=900,
        color="black",
        zorder=5,
        label="majority",
    )
    ax.set_xticks(np.arange(len(splits)))
    ax.set_xticklabels([SPLIT_LABEL[s] for s in splits])
    ax.set_ylabel("macro F1")
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(frameon=False, ncol=7, fontsize=7.5, loc="upper right")
    save(fig, name)


def importance_bar(shares, name):
    """Bar chart of boosted-tree feature importance grouped by source.

    `shares` maps source -> (mean share, std over folds).
    """
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    names = list(shares)
    means = [shares[n][0] for n in names]
    stds = [shares[n][1] for n in names]
    ax.barh(
        names,
        means,
        xerr=stds,
        color=[SOURCE_COLOR[n] for n in names],
        ecolor=INK,
        capsize=3,
    )
    ax.set_xlabel("share of total gain (mean ± std over the 8 folds)")
    ax.invert_yaxis()
    save(fig, name)


def confusion_pair(items, name):
    """Two or more confusion matrices (rows true, cols predicted) side by side.

    `items` is a list of (title, matrix, class names).
    """
    fig, axes = plt.subplots(1, len(items), figsize=(4.3 * len(items), 3.6))
    for ax, (title, matrix, classes) in zip(np.atleast_1d(axes), items):
        ax.imshow(
            matrix / matrix.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1
        )
        ax.grid(False)
        for i in range(len(classes)):
            for j in range(len(classes)):
                dark = matrix[i, j] / matrix[i].sum() > 0.5
                ax.text(
                    j,
                    i,
                    matrix[i, j],
                    ha="center",
                    va="center",
                    color="white" if dark else INK,
                    fontsize=12,
                )
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title, fontsize=9)
    save(fig, name)


def placeholder_screenshot(name):
    """Grey placeholder for the live-demo screenshot (to be replaced)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_facecolor("#eeeeee")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.text(
        0.5,
        0.5,
        "PLACEHOLDER\nreplace figures/live_demo.png with a\n"
        "screenshot of live_posture.py",
        ha="center",
        va="center",
        fontsize=14,
        color=MUTED,
        transform=ax.transAxes,
    )
    save(fig, name)


def identity_bar(identity, chance, name):
    """Bar chart: accuracy of predicting the source video from each feature set.

    `identity` maps feature set -> (mean accuracy, std over folds).
    """
    fig, ax = plt.subplots(figsize=(8, 3.4))
    names = list(identity)
    means = [100 * identity[n][0] for n in names]
    stds = [100 * identity[n][1] for n in names]
    ax.bar(names, means, yerr=stds, color="#9aa5b1", ecolor=INK, capsize=3)
    ax.axhline(
        100 * chance,
        color=INK,
        ls="--",
        lw=1.5,
        label=f"chance ({100 * chance:.1f}%)",
    )
    ax.set_ylabel("accuracy at naming the video (%)")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", labelrotation=25)
    ax.legend(frameon=False)
    save(fig, name)
