"""Tables for the notebook: pretraining gain, per-class recall, detailed
results."""

import pandas as pd

E_NAME, F_NAME = "E ResNet-18 ImageNet", "F ResNet-18 random"
TABLE_COLS = [
    ("LOVO", "Leave-one-video-out"),
    ("sweater→tight", "Sweater → tight"),
    ("tight→sweater", "Tight → sweater"),
    ("B→A", "Instructor B → A"),
    ("A→B", "Instructor A → B"),
]


def pretrain_markdown(res):
    """Markdown table for the 'outside data' section: accuracy of random vs
    ImageNet ResNet-18 and the gain per split."""
    head = (
        "| | "
        + " | ".join(n for _, n in TABLE_COLS)
        + " |\n|---|"
        + "---|" * len(TABLE_COLS)
        + "\n"
    )
    # Accuracy of the random-weight (F) and ImageNet (E) networks.
    f = [res[(F_NAME, s)]["acc"] for s, _ in TABLE_COLS]
    e = [res[(E_NAME, s)]["acc"] for s, _ in TABLE_COLS]
    row = (
        lambda n, v: f"| {n} | "
        + " | ".join(f"{100*x:.1f}%" for x in v)
        + " |\n"
    )
    drow = (
        "| $\\Delta_{\\text{pretrain}}$ | "
        + " | ".join(f"{100*(a-b):+.1f} pts" for a, b in zip(e, f))
        + " |\n"
    )
    return (
        head
        + row("ResNet-18, random weights", f)
        + row("ResNet-18, ImageNet weights", e)
        + drow
    )


def pretrain_per_class(res, res3):
    """DataFrame: recall of ImageNet vs random ResNet-18 per class and split,
    with the difference (pretraining gain)."""
    # One row per split and class: recall with ImageNet vs random weights.
    rows = []
    for s, n in TABLE_COLS + [("blocks5", "5 time blocks (3-class)")]:
        R = res3 if s == "blocks5" else res
        for k, cname in {0: "good", 1: "arch", 2: "slouch"}.items():
            if k in R[(E_NAME, s)]["recall"]:
                e, f = R[(E_NAME, s)]["recall"][k], R[(F_NAME, s)]["recall"][k]
                rows.append(
                    {
                        "split": n,
                        "class": cname,
                        "recall ImageNet": e,
                        "recall random": f,
                        "gain (E−F)": e - f,
                    }
                )
    return pd.DataFrame(rows).round(3)


def detail_table(res, splits, conds):
    """Long table with fold mean ± std, macro-F1, baseline and per-class recall
    for every condition x split."""
    rows = []
    # One row per condition and split, with fold spread and per-class recall.
    for c in conds:
        for s in splits:
            r = res[(c, s)]
            rows.append(
                {
                    "condition": c,
                    "split": s,
                    "n_test": r["n_test"],
                    "test videos/blocks": r["n_test_videos"],
                    "acc": round(r["acc"], 3),
                    "95% CI": f"[{r['acc_lo']:.2f}, {r['acc_hi']:.2f}]",
                    "macro F1": round(r["macro_f1"], 3),
                    "baseline": round(r["baseline"], 3),
                    "fold mean±std": (
                        f"{r['fold_mean']:.2f} ± {r['fold_std']:.2f}"
                        if r["n_folds"] > 1
                        else "single fold"
                    ),
                    **{
                        f"recall {n}": round(v, 2)
                        for n, v in zip(
                            ["good", "arch", "slouch"], r["recall"].values()
                        )
                    },
                }
            )
    return pd.DataFrame(rows)
