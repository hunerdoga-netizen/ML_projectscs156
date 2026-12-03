"""Follower selection among Keypoint R-CNN detections: leftmost on first frame,
then nearest-hip tracking."""

import numpy as np


def hip_mid(kp):
    """Hip midpoint (x, y) of one person's (17,3) keypoints."""
    return kp[[11, 12], :2].mean(0)


def select_followers(kp_all):
    """Given (N,P,17,3) per-frame detections, return follower index per frame
    (-1 if none)."""
    N = len(kp_all)
    out = -np.ones(N, int)
    prev = None
    for t in range(N):
        people = [
            p
            for p in range(kp_all.shape[1])
            if not np.isnan(kp_all[t, p, 0, 0])
        ]
        if not people:
            continue
        # Hip midpoint of each detected person in this frame.
        hips = {p: hip_mid(kp_all[t, p]) for p in people}
        if prev is None:
            pick = min(people, key=lambda p: hips[p][0])  # leftmost
        else:
            pick = min(
                people, key=lambda p: np.linalg.norm(hips[p] - prev)
            )  # nearest to previous follower
        out[t] = pick
        prev = hips[pick]
    return out
