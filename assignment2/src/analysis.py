"""Analyses: MediaPipe vs Keypoint R-CNN agreement and detection rates."""

import numpy as np, pandas as pd
from .data import ASPECT


def hip_mid_and_torso(kp_or_lm, lh, rh, ls, rs):
    """Hip midpoint and torso length (aspect-corrected) from left/right hip &
    shoulder indices."""
    sc = np.array([ASPECT, 1.0])
    hip = (kp_or_lm[:, lh, :2] + kp_or_lm[:, rh, :2]) / 2 * sc
    sh = (kp_or_lm[:, ls, :2] + kp_or_lm[:, rs, :2]) / 2 * sc
    return hip, np.linalg.norm(sh - hip, axis=1)


def agreement(d, keep):
    """Distance between MediaPipe hip midpoint and R-CNN follower hip midpoint,
    in torso lengths (frames with 2+ people)."""
    f, merged = (d.follower, d.merged)
    ok = ~merged & keep
    # Hip midpoints of MediaPipe and of the R-CNN follower.
    hm, _ = hip_mid_and_torso(d.mp, 23, 24, 11, 12)
    kpf = d.kp[np.arange(len(f)), np.where(f < 0, 0, f)]
    hk, _ = hip_mid_and_torso(kpf, 11, 12, 5, 6)
    _, tm = hip_mid_and_torso(
        d.mp, 23, 24, 11, 12
    )  # MediaPipe torso: R-CNN torso can collapse
    # Distance in torso lengths, so it does not depend on camera distance.
    dist = np.linalg.norm(hm - hk, axis=1) / tm
    dist = np.where(ok, dist, np.nan)
    df = d.meta.assign(dist=dist)
    s = (
        df[ok]
        .groupby("video")
        .dist.agg(
            median="median",
            mean="mean",
            pct_disagree=lambda x: 100 * np.mean(x > 0.5),
            n="size",
        )
    )
    return s, dist


def detection_rates(d, keep):
    """Per-video detection rates: MediaPipe found/kept, R-CNN >=1 person, R-CNN
    2+ people (follower identifiable)."""
    merged = d.merged
    # One row per video: share of frames where each detector found someone.
    df = pd.DataFrame(
        {
            "video": d.meta.video,
            "mp_detected": ~np.isnan(d.angle),
            "mp_kept_after_cleaning": keep,
            "rcnn_any_person": d.npeople >= 1,
            "rcnn_2plus_follower_found": ~merged,
        }
    )[
        d.in_range
    ]  # kept time ranges only
    r = 100 * df.groupby("video").mean()
    r["pct_merged_ambiguous"] = 100 - r.rcnn_2plus_follower_found
    allrow = 100 * df.drop(columns="video").mean()
    allrow["pct_merged_ambiguous"] = 100 - allrow.rcnn_2plus_follower_found
    r.loc["ALL"] = allrow
    return r
