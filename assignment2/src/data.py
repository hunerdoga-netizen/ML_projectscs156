"""Load the cached features and build the six feature sets (conditions A-F)."""

from dataclasses import dataclass
import numpy as np, pandas as pd
from .config import CACHE, VIDEOS, COCO_TO_MP

CLASS_NAMES = {0: "good", 1: "arch", 2: "slouch"}
ASPECT = (
    1080 / 1920
)  # all videos are 1080x1920 portrait once rotation metadata is applied
MIN_TORSO = 0.03  # torso shorter than 3% of image height = degenerate detection


@dataclass
class Data:
    """Container for every cached array, aligned row-by-row with `meta`."""

    meta: pd.DataFrame
    mp: np.ndarray
    angle: np.ndarray
    kp: np.ndarray
    npeople: np.ndarray
    res_i: np.ndarray
    res_r: np.ndarray
    follower: np.ndarray = (
        None  # set in the notebook: R-CNN follower index per frame (-1 = none)
    )
    merged: np.ndarray = (
        None  # set in the notebook: True where < 2 people detected
    )
    in_range: np.ndarray = (
        None  # set in the notebook: frame is outside the excluded time ranges
    )


FEATURES = ["idx", "mp", "angle", "kp", "npeople", "res_imagenet", "res_random"]


def load_all():
    """Load the per-video .npy caches into one Data object (rows = frames)."""
    parts = {name: [] for name in FEATURES}
    tables = []
    for video, label in VIDEOS.items():
        stem = CACHE / video.replace(".MOV", "")
        for name in FEATURES:
            parts[name].append(np.load(f"{stem}_{name}.npy"))
        tables.append(
            pd.DataFrame(
                {
                    "video": video,
                    "frame_idx": parts["idx"][-1],
                    "label": label,
                }
            )
        )
    meta = pd.concat(tables, ignore_index=True)
    stacked = {name: np.concatenate(parts[name]) for name in FEATURES}
    return Data(
        meta,
        stacked["mp"],
        stacked["angle"],
        stacked["kp"],
        stacked["npeople"],
        stacked["res_imagenet"],
        stacked["res_random"],
    )


def normalize_skeleton(pts, l_sh, r_sh, l_hip, r_hip):
    """Center on hip midpoint and divide by torso length; pts (N,K,2) in image-
    fraction coords -> (N, 2K)."""
    # Undo the 1080:1920 aspect ratio so x and y use the same units.
    sc = np.array(
        [ASPECT, 1.0], np.float32
    )  # undo the 1080:1920 aspect distortion
    pts = pts * sc
    hip = (l_hip + r_hip) / 2 * sc
    sh = (l_sh + r_sh) / 2 * sc
    # Torso length = distance from hip midpoint to shoulder midpoint.
    torso = np.linalg.norm(sh - hip, axis=1, keepdims=True)
    torso[torso < MIN_TORSO] = (
        np.nan
    )  # collapsed/degenerate skeleton -> invalid
    return ((pts - hip[:, None, :]) / torso[:, :, None]).reshape(len(pts), -1)


def skeleton_features(d):
    """Build the 3 normalized skeleton feature matrices (mp33, mp17, kp17) with
    NaN rows where undefined."""
    # MediaPipe landmark indices: 11/12 shoulders, 23/24 hips.
    xy = d.mp[:, :, :2]
    mp33 = normalize_skeleton(xy, xy[:, 11], xy[:, 12], xy[:, 23], xy[:, 24])
    mp17 = normalize_skeleton(
        xy[:, COCO_TO_MP], xy[:, 11], xy[:, 12], xy[:, 23], xy[:, 24]
    )
    # Pick the follower's 17 keypoints out of all detected people.
    f = d.follower
    kpf = np.full((len(f), 17, 2), np.nan, np.float32)
    ok = f >= 0
    kpf[ok] = d.kp[np.where(ok)[0], f[ok]][:, :, :2]
    kp17 = normalize_skeleton(kpf, kpf[:, 5], kpf[:, 6], kpf[:, 11], kpf[:, 12])
    return mp33, mp17, kp17, kpf


def build_conditions(d, keep):
    """Return {condition: dict(X, mask, pca)} for conditions A-F plus C
    restricted to D's frames."""
    mp33, mp17, kp17, _ = skeleton_features(d)
    merged = d.merged
    # fin: rows without any NaN.
    fin = lambda X: ~np.isnan(X).any(1)
    # Frames where Keypoint R-CNN found both dancers: used for D and C*.
    sub = keep & ~merged & fin(kp17) & fin(mp17)
    return {
        "A angle": dict(X=d.angle[:, None], mask=keep, pca=False),
        "B MediaPipe-33 + PCA": dict(X=mp33, mask=keep & fin(mp33), pca=True),
        "C MediaPipe-17 + PCA": dict(X=mp17, mask=keep & fin(mp17), pca=True),
        "C* MediaPipe-17 (R-CNN subset)": dict(X=mp17, mask=sub, pca=True),
        "D R-CNN-17 + PCA (R-CNN subset)": dict(X=kp17, mask=sub, pca=True),
        "E ResNet-18 ImageNet": dict(X=d.res_i, mask=keep, pca=False),
        "F ResNet-18 random": dict(X=d.res_r, mask=keep, pca=False),
    }
