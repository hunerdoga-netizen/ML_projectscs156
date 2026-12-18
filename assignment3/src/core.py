"""Core functions of Pipeline 3 (one definition, used by notebook and tests).

The notebook prints the source of these functions, so the method stays
visible in the PDF.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupKFold

from .experiments import group_order


def angle_at(a, b, c):
    """Angle in degrees at point b between the rays b->a and b->c."""
    u, v = a - b, c - b
    cosine = (u * v).sum(axis=1) / (
        np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9
    )
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def signed_trunk_lean(xy):
    """Lean of the hip->shoulder line from vertical, in degrees.

    + = leaning forward (slouch), - = leaning back (arch). `xy` holds
    aspect-corrected landmark positions (frames, 33, 2).
    """
    hip = (xy[:, 23] + xy[:, 24]) / 2
    shoulder = (xy[:, 11] + xy[:, 12]) / 2
    # The nose sits ahead of the hips, so it tells which way I face.
    facing = np.where(xy[:, 0, 0] > hip[:, 0], 1.0, -1.0)
    trunk = shoulder - hip  # image y points down, so "up" is -y
    return np.degrees(np.arctan2(trunk[:, 0] * facing, -trunk[:, 1]))


def get_splits(name, meta):
    """List of (train, test) row positions, always split by video."""
    video = meta.video.values
    instructor = meta.instructor.values
    outfit = meta.outfit.values
    rows = np.arange(len(meta))
    if name == "LOVO":  # leave-one-video-out
        n_videos = len(np.unique(video))
        ids = [group_order(v) for v in video]  # fixed fold order
        return list(GroupKFold(n_splits=n_videos).split(rows, groups=ids))
    if name == "blocks5":  # 3-class only: 5 time blocks per video (optimistic)
        ids = [group_order(b) for b in meta.group_block.values]
        return list(GroupKFold(n_splits=5).split(rows, groups=ids))
    # distribution shift: train on one condition, test on another
    sweater = (instructor == "B") & (outfit == "sweater")
    tight = (instructor == "B") & (outfit == "tight")
    pairs = {
        "sweater→tight": (sweater, tight),
        "tight→sweater": (tight, sweater),
        "A→B": (instructor == "A", instructor == "B"),
        "B→A": (instructor == "B", instructor == "A"),
    }
    train, test = pairs[name]
    return [(rows[train], rows[test])]


def balanced_accuracy_of_cut(x, y, cut, arch_below):
    """Balanced accuracy of "arch if x < cut" (or "arch if x >= cut")."""
    says_arch = x < cut if arch_below else x >= cut
    arch_recall = says_arch[y == 1].mean()
    good_recall = (~says_arch[y == 0]).mean()
    return (arch_recall + good_recall) / 2


def search_threshold(x, y):
    """Cut point and side with the best balanced accuracy on (x, y)."""
    cuts = np.unique(np.percentile(x, np.linspace(1, 99, 197)))
    best_score, best_cut, best_side = -1.0, None, None
    for arch_below in (True, False):
        for cut in cuts:
            score = balanced_accuracy_of_cut(x, y, cut, arch_below)
            if score > best_score:
                best_score, best_cut, best_side = score, cut, arch_below
    return best_cut, best_side


class ThresholdRule(BaseEstimator, ClassifierMixin):
    """One feature, one cut point: predict arch (1) on one side, else good (0).

    fixed=None: the cut point and side are chosen on the training frames only
    (H1, H2). fixed=160: a rule written down before looking at data (H0).
    """

    def __init__(self, fixed=None):
        self.fixed = fixed

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        if self.fixed is None:
            self.threshold_, self.arch_below_ = search_threshold(X[:, 0], y)
        else:
            self.threshold_, self.arch_below_ = self.fixed, True
        return self

    def predict(self, X):
        below = X[:, 0] < self.threshold_
        return (below if self.arch_below_ else ~below).astype(int)


def unit(v):
    """Scale vectors to length 1, so a dot product is a cosine similarity."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def class_embeddings(prompt_emb, wordings=(0, 1, 2, 3)):
    """One unit vector per class: the average of the chosen wordings.

    `prompt_emb` maps class name -> unit text vectors (wordings, 512).
    """
    return np.stack(
        [
            unit(prompt_emb[cls][list(wordings)].mean(axis=0))
            for cls in prompt_emb
        ]
    )


def zero_shot_probabilities(image_emb, class_emb, scale=100.0):
    """Softmax over classes of (scale x cosine similarity to the prompts)."""
    logits = scale * unit(image_emb) @ class_emb.T
    logits -= logits.max(axis=1, keepdims=True)  # numerical stability
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


class ZeroShotCLIP(BaseEstimator, ClassifierMixin):
    """Pick the class whose prompts are most similar to the image. No labels."""

    def __init__(self, class_emb, class_ids, scale=100.0):
        self.class_emb = class_emb
        self.class_ids = class_ids
        self.scale = scale

    def fit(self, X, y):
        self.classes_ = np.array(self.class_ids)  # nothing is learned
        return self

    def predict(self, X):
        class_emb = self.class_emb[self.classes_]
        probs = zero_shot_probabilities(X, class_emb, self.scale)
        return self.classes_[probs.argmax(axis=1)]
