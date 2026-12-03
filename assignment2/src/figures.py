"""All figures for the notebook (saved at 200 dpi into figures/) and the frame-
image cache."""

import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torchvision
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import CACHE, FIGS, SEED
from .frames import read_frames
from .data import CLASS_NAMES
from .experiments import group_order
from .viz import draw_mp, draw_kp

DPI = 200
COND_COLOR = {
    "A": "#257de0",
    "B": "#f47230",
    "C": "#00b894",
    "D": "#f2a600",
    "E": "#ee7fac",
    "F": "#008a17",
}
INK, MUTED = "#191919", "#666666"
SPLIT_LABEL = {
    "LOVO": "Leave-one-\nvideo-out",
    "sweater→tight": "Sweater→\ntight",
    "tight→sweater": "Tight→\nsweater",
    "A→B": "Instructor\nA→B",
    "B→A": "Instructor\nB→A",
    "blocks5": "5 time blocks\n(3-class)",
}
DISPLAY = {"A angle": "A — angle (Pipeline 1 baseline, REUSED)"}


MAIN = [
    "A angle",
    "B MediaPipe-33 + PCA",
    "C MediaPipe-17 + PCA",
    "D R-CNN-17 + PCA (R-CNN subset)",
    "E ResNet-18 ImageNet",
    "F ResNet-18 random",
]


def style():
    """Apply a clean, recessive matplotlib style."""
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


def get_frames(pairs):
    """Return {(video, idx): RGB uint8 540x960}; frames are cached as JPEGs in
    cache/frames/."""
    (CACHE / "frames").mkdir(exist_ok=True)
    out, need = {}, {}
    for v, i in pairs:
        f = CACHE / "frames" / f"{v[:-4]}_{i}.jpg"
        if f.exists():
            out[(v, i)] = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        else:
            need.setdefault(v, []).append(i)
    for v, idxs in need.items():
        for i, rgb in read_frames(v, idxs):
            small = cv2.resize(rgb, (540, 960))
            out[(v, i)] = small
            cv2.imwrite(
                str(CACHE / "frames" / f"{v[:-4]}_{i}.jpg"),
                cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
            )
    return out


def save(fig, name):
    """Save a figure to figures/ at 200 dpi."""
    fig.savefig(FIGS / name, dpi=DPI, bbox_inches="tight", facecolor="white")


# ---------- results table / bar chart / confusion matrices ----------
def fmt_cell(r):
    """One table cell: macro F1 with its CI (headline), then accuracy and
    baseline."""
    f1 = f"F1 {r['macro_f1']:.2f} [{r['f1_lo']:.2f}–{r['f1_hi']:.2f}]"
    acc = f"acc {100*r['acc']:.0f}% · base {100*r['baseline']:.0f}%"
    return f"{f1}\n{acc}"


def results_matrix(res, splits, conds):
    """DataFrame of formatted cells (conditions x splits)."""
    return pd.DataFrame(
        {
            SPLIT_LABEL[s].replace("\n", " "): [
                fmt_cell(res[(c, s)]) if (c, s) in res else "" for c in conds
            ]
            for s in splits
        },
        index=[DISPLAY.get(c, c) for c in conds],
    )


def results_table_figure(res, splits, conds, name, title):
    """Render the conditions x splits table (accuracy [95% CI], macro F1,
    baseline) as an image."""
    M = results_matrix(res, splits, conds)
    fig, ax = plt.subplots(
        figsize=(2.3 * len(splits) + 2.6, 0.62 * len(conds) + 1.2)
    )
    ax.axis("off")
    t = ax.table(
        cellText=M.values,
        rowLabels=M.index,
        colLabels=M.columns,
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 2.1)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#f1f1f1")
    ax.set_title(title, fontsize=10, pad=8)
    save(fig, name)
    return fig, M


def bar_chart(res, splits, conds, name, title):
    """Grouped bars of macro F1 with 95% video-bootstrap CIs; dashes mark the
    majority-class baseline."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.8 / len(conds)
    x = np.arange(len(splits))
    for k, c in enumerate(conds):
        f1 = np.array([res[(c, s)]["macro_f1"] for s in splits])
        lo = np.array([res[(c, s)]["f1_lo"] for s in splits])
        hi = np.array([res[(c, s)]["f1_hi"] for s in splits])
        pos = x + (k - (len(conds) - 1) / 2) * width
        label = DISPLAY.get(c, c)
        ax.bar(
            pos, f1, width * 0.9, color=COND_COLOR[c[0]], label=label, zorder=3
        )
        ax.errorbar(
            pos,
            f1,
            yerr=[f1 - lo, hi - f1],
            fmt="none",
            ecolor=INK,
            elinewidth=0.9,
            capsize=2,
            zorder=4,
        )
    for i, s in enumerate(splits):
        base = np.mean([res[(c, s)]["baseline_f1"] for c in conds])
        ax.hlines(
            base,
            i - 0.42,
            i + 0.42,
            color="black",
            ls=(0, (3, 2)),
            lw=1.3,
            zorder=5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_LABEL[s] for s in splits])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Macro F1")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="black", ls=(0, (3, 2)), lw=1.3))
    labels.append("majority-class baseline")
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    ax.set_title(title, loc="left", fontsize=10)
    save(fig, name)
    return fig


def best_skeleton(res):
    """Name of the skeleton condition (B, C or D) with the highest leave-one-
    video-out accuracy."""
    cands = [c for c in MAIN if c[0] in "BCD"]
    return max(cands, key=lambda c: res[(c, "LOVO")]["acc"])


def confusion_figure(res, conds, split, name, classes=(0, 1)):
    """Row-normalized confusion matrices (with counts) for the given conditions
    on one split."""
    fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.9))
    for ax, c in zip(np.atleast_1d(axes), conds):
        M = res[(c, split)]["conf"]
        P = M / M.sum(1, keepdims=True).clip(1)
        ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        names = [CLASS_NAMES[k] for k in res[(c, split)]["classes"]]
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(
                    j,
                    i,
                    f"{M[i,j]}\n{100*P[i,j]:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if P[i, j] > 0.55 else INK,
                    fontsize=9,
                )
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(
            f"{c}\n{split}: acc {100*res[(c,split)]['acc']:.0f}%", fontsize=9
        )
    save(fig, name)
    return fig


# ---------- Grad-CAM ----------
def train_linear_head(X, y, n_classes=3, epochs=400):
    """Train a trainable linear head (PyTorch, Adam, cross-entropy, class-
    balanced) on frozen ResNet features."""
    torch.manual_seed(SEED)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt, yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y)
    w = torch.tensor(
        len(y) / (n_classes * np.bincount(y, minlength=n_classes)),
        dtype=torch.float32,
    )
    head = nn.Linear(X.shape[1], n_classes)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(head(Xt), yt, weight=w)
        loss.backward()
        opt.step()
    return head, mu, sd, loss.item()


def gradcam_figure(d, keep, grad_cam, name="gradcam.png"):
    """Grad-CAM on 6 frames (2 per class): ImageNet ResNet-18 backbone +
    trainable linear head on layer4."""
    rng = np.random.default_rng(SEED)
    meta = d.meta
    rows = np.where(keep)[0]
    head, mu, sd, loss = train_linear_head(
        d.res_i[rows], meta.label.values[rows]
    )
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
    body = nn.Sequential(*list(net.children())[:-2])
    vids = {
        0: ["instructorA_good1.MOV", "instructorB_good1_tightclothes.MOV"],
        1: ["instructorB_bad1.MOV", "instructorB_bad1_tightclothes.MOV"],
        2: ["instructorBslouching1_tightclothes.MOV"] * 2,
    }
    picks = []
    for c, vs in vids.items():
        for v in vs:
            cand = np.where(keep & (meta.video == v).values)[0]
            picks.append(int(rng.choice(cand)))
    imgs = get_frames([(meta.video[i], int(meta.frame_idx[i])) for i in picks])
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    fig, axes = plt.subplots(2, 6, figsize=(15, 6.6))
    for k, i in enumerate(picks):
        img = imgs[(meta.video[i], int(meta.frame_idx[i]))]
        x = torch.tensor(
            ((cv2.resize(img, (224, 224)) / 255.0 - mean) / std).transpose(
                2, 0, 1
            ),
            dtype=torch.float32,
        )[None]
        cam, pred, prob, _ = grad_cam(
            body, head, mu, sd, x, (img.shape[1], img.shape[0])
        )
        a0, a1 = axes[0, k], axes[1, k]
        a0.imshow(img)
        a0.axis("off")
        true = CLASS_NAMES[meta.label[i]]
        a0.set_title(
            f"{meta.video[i][:-4]}\ntrue: {true} | pred: "
            f"{CLASS_NAMES[pred]} ({prob:.2f})",
            fontsize=8,
        )
        a1.imshow(img)
        a1.imshow(cam, cmap="jet", alpha=0.5)
        a1.axis("off")
    fig.suptitle(
        "Grad-CAM (ImageNet ResNet-18 + linear head, last conv block); "
        "head trained on all cleaned frames, so this explains rather than "
        "evaluates",
        fontsize=9,
    )
    plt.tight_layout()
    save(fig, name)
    return fig, picks


# ---------- skeleton comparison / disagreement ----------
def overlay(img, d, i, f_idx, mp=True, rcnn=True, thick=4):
    """Draw MediaPipe (yellow) and Keypoint R-CNN people (red, follower green)
    for row i on a copy of img."""
    out = cv2.cvtColor(img.copy(), cv2.COLOR_RGB2BGR)
    if mp:
        draw_mp(out, d.mp[i], (0, 220, 255))
    if rcnn:
        for p in range(d.kp.shape[1]):
            if not np.isnan(d.kp[i, p, 0, 0]):
                draw_kp(
                    out,
                    d.kp[i, p],
                    (0, 230, 0) if p == f_idx else (40, 40, 255),
                    thick + 2 if p == f_idx else 2,
                )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def side_by_side(d, keep, dist, name="skeleton_comparison.png"):
    """4 frames: MediaPipe (top) vs Keypoint R-CNN (bottom); three agreeing
    frames and the worst disagreement."""
    meta = d.meta
    f, merged = d.follower, d.merged
    rng = np.random.default_rng(SEED)
    ok = keep & ~merged & ~np.isnan(dist)
    agree = [
        rng.choice(np.where(ok & (meta.video == v).values & (dist < 0.2))[0])
        for v in ["instructorB_good1.MOV", "instructorB_bad1_tightclothes.MOV", "instructorA_bad1.MOV"]
    ]
    worst = int(np.nanargmax(np.where(ok, dist, -1)))
    picks = list(map(int, agree)) + [worst]
    imgs = get_frames([(meta.video[i], int(meta.frame_idx[i])) for i in picks])
    fig, axes = plt.subplots(2, 4, figsize=(13, 12))
    for k, i in enumerate(picks):
        img = imgs[(meta.video[i], int(meta.frame_idx[i]))]
        axes[0, k].imshow(overlay(img, d, i, f[i], True, False))
        axes[1, k].imshow(overlay(img, d, i, f[i], False, True))
        axes[0, k].set_title(
            f"{meta.video[i][:-4]} · hip distance {dist[i]:.2f} torso"
            + ("\nDISAGREEMENT" if k == 3 else ""),
            fontsize=8,
        )
        for a in axes[:, k]:
            a.axis("off")
    axes[0, 0].text(
        -0.02,
        0.5,
        "MediaPipe (yellow)",
        transform=axes[0, 0].transAxes,
        rotation=90,
        va="center",
        ha="right",
    )
    axes[1, 0].text(
        -0.02,
        0.5,
        "Keypoint R-CNN (green = follower)",
        transform=axes[1, 0].transAxes,
        rotation=90,
        va="center",
        ha="right",
    )
    plt.tight_layout()
    save(fig, name)
    return fig


# ---------- error analysis ----------
def error_frames(d, res, conds, split="LOVO", n=6):
    """Rows (of d.meta) misclassified by every model in `conds` (a model only
    counts where it made a prediction)."""
    wrong, seen = {}, {}
    for c in conds:
        r = res[(c, split)]
        for i, t, p in zip(r["test_idx"], r["y_true"], r["y_pred"]):
            seen[i] = seen.get(i, 0) + 1
            wrong[i] = wrong.get(i, 0) + (t != p)
    allw = [
        i for i in wrong if wrong[i] == seen[i] and seen[i] >= len(conds) - 1
    ]
    meta = d.meta
    rng = np.random.default_rng(SEED)
    by = {}
    for i in allw:
        by.setdefault(meta.video[i], []).append(i)
    picks = []
    while len(picks) < n and any(by.values()):
        for v in sorted(by, key=group_order):
            if by[v] and len(picks) < n:
                picks.append(int(by[v].pop(rng.integers(len(by[v])))))
    return picks, len(allw)


def error_figure(d, res, conds, name="error_analysis.png"):
    """Show 6 frames that every model got wrong in leave-one-video-out."""
    picks, total = error_frames(d, res, conds)
    meta = d.meta
    f = d.follower
    imgs = get_frames([(meta.video[i], int(meta.frame_idx[i])) for i in picks])
    fig, axes = plt.subplots(1, len(picks), figsize=(2.6 * len(picks), 5.6))
    for a, i in zip(np.atleast_1d(axes), picks):
        preds = {
            c[0]: CLASS_NAMES[
                res[(c, "LOVO")]["y_pred"][
                    list(res[(c, "LOVO")]["test_idx"]).index(i)
                ]
            ]
            for c in conds
            if i in set(res[(c, "LOVO")]["test_idx"])
        }
        a.imshow(
            overlay(
                imgs[(meta.video[i], int(meta.frame_idx[i]))],
                d,
                i,
                f[i],
                True,
                False,
            )
        )
        a.axis("off")
        wrong = sorted(set(preds.values()))
        a.set_title(
            f"{meta.video[i][:-4]} f{meta.frame_idx[i]}\n"
            f"true {CLASS_NAMES[meta.label[i]]}; all predict {wrong}",
            fontsize=7,
        )
    fig.suptitle(
        "Frames misclassified by every model (A–F) in leave-one-video-out: "
        f"{total} such frames",
        fontsize=9,
    )
    plt.tight_layout()
    save(fig, name)
    return fig, picks, total
