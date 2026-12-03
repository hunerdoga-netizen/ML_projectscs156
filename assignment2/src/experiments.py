"""Metric helpers shared by the notebook (run_experiment, splits, bootstrap live
in the notebook itself)."""

import numpy as np
from .config import VIDEO_ORDER

BINARY_SPLITS = ["LOVO", "sweater→tight", "tight→sweater", "A→B", "B→A"]


def group_order(label):
    """Sort key of a video name or a "video#block" label (see VIDEO_ORDER)."""
    video, _, block = str(label).partition("#")
    return VIDEO_ORDER.index(video) * 10 + (int(block) if block else 0)


def conf_from_pred(y, p, classes):
    """Confusion matrix (rows=true, cols=pred) over `classes`."""
    # Map each class label to its row/column in the matrix.
    idx = {c: i for i, c in enumerate(classes)}
    M = np.zeros((len(classes),) * 2, int)
    for a, b in zip(y, p):
        M[idx[a], idx[b]] += 1
    return M


def metrics_from_conf(M):
    """Accuracy, macro-F1 (over classes with support or predictions) and per-
    class recall from a confusion matrix."""
    # Per class: TP = diagonal, FN = rest of the row, FP = rest of the column.
    tp = np.diag(M).astype(float)
    fn = M.sum(1) - tp
    fp = M.sum(0) - tp
    # F1 = 2TP / (2TP + FP + FN). Classes with no frames at all give NaN.
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)
    rec = np.where(
        M.sum(1) > 0, tp / np.where(M.sum(1) > 0, M.sum(1), 1), np.nan
    )
    return tp.sum() / M.sum(), np.nanmean(f1), rec
