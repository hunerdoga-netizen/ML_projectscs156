"""Load the cached features of the 8 videos (one row per sampled frame)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CACHE, VIDEOS

CLASS_NAMES = {0: "good", 1: "arch", 2: "slouch"}
# All videos are 1080x1920 portrait once the rotation metadata is applied.
ASPECT = 1080 / 1920
# A torso shorter than 3% of the image height is a degenerate detection.
MIN_TORSO = 0.03

INSTRUCTOR = {
    "instructorA_good1.MOV": "A",
    "instructorA_bad1.MOV": "A",
    "instructorB_good1.MOV": "B",
    "instructorB_bad1.MOV": "B",
    "instructorB_good1_tightclothes.MOV": "B",
    "instructorB_good2_tightclothes.MOV": "B",
    "instructorB_bad1_tightclothes.MOV": "B",
    "instructorBslouching1_tightclothes.MOV": "B",
}
OUTFIT = {
    "instructorA_good1.MOV": "normal",
    "instructorA_bad1.MOV": "normal",
    "instructorB_good1.MOV": "sweater",
    "instructorB_bad1.MOV": "sweater",
    "instructorB_good1_tightclothes.MOV": "tight",
    "instructorB_good2_tightclothes.MOV": "tight",
    "instructorB_bad1_tightclothes.MOV": "tight",
    "instructorBslouching1_tightclothes.MOV": "tight",
}
FEATURES = ["idx", "mp", "angle", "res_imagenet", "res_random", "clip"]


@dataclass
class Data:
    """Every cached array, aligned row by row with `meta`."""

    meta: pd.DataFrame
    mp: np.ndarray  # (N, 33, 3): x, y, visibility
    angle: np.ndarray  # left shoulder-hip-knee angle (Pipeline 1 feature)
    res_i: np.ndarray  # ResNet-18, ImageNet weights, 512 numbers
    res_r: np.ndarray  # ResNet-18, random weights, 512 numbers
    clip: np.ndarray  # CLIP ViT-B/32 image embedding, 512 numbers


def load_all():
    """Stack the per-video .npy files into one Data object."""
    parts = {name: [] for name in FEATURES}
    tables = []
    for video, label in VIDEOS.items():
        stem = CACHE / video.replace(".MOV", "")
        for name in FEATURES:
            parts[name].append(np.load(f"{stem}_{name}.npy"))
        frames = pd.DataFrame(
            {"video": video, "frame_idx": parts["idx"][-1], "label": label}
        )
        tables.append(frames)
    meta = pd.concat(tables, ignore_index=True)
    meta["instructor"] = meta.video.map(INSTRUCTOR)
    meta["outfit"] = meta.video.map(OUTFIT)
    stacked = {name: np.concatenate(parts[name]) for name in FEATURES}
    return Data(
        meta,
        stacked["mp"],
        stacked["angle"],
        stacked["res_imagenet"],
        stacked["res_random"],
        stacked["clip"],
    )


def normalize_skeleton(pts, l_sh, r_sh, l_hip, r_hip):
    """Center on the hip midpoint, divide by torso length -> (N, 2K).

    Coordinates are image fractions, so x is first rescaled by the aspect
    ratio to make x and y use the same units.
    """
    scale = np.array([ASPECT, 1.0], np.float32)
    pts = pts * scale
    hip = (l_hip + r_hip) / 2 * scale
    shoulder = (l_sh + r_sh) / 2 * scale
    torso = np.linalg.norm(shoulder - hip, axis=1, keepdims=True)
    torso[torso < MIN_TORSO] = np.nan  # collapsed skeleton -> invalid row
    return ((pts - hip[:, None, :]) / torso[:, :, None]).reshape(len(pts), -1)


def skeleton_features(d):
    """MediaPipe 33 landmarks, normalized (N, 66); NaN where undefined."""
    xy = d.mp[:, :, :2]
    return normalize_skeleton(xy, xy[:, 11], xy[:, 12], xy[:, 23], xy[:, 24])
