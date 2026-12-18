"""Label-free frame cleaning (Reused from Pipeline 2, unchanged)."""

import numpy as np
import pandas as pd

from .config import FPS

# Time ranges [start, end) in seconds where I am out of frame or cut off by
# the image edge. Found by watching the videos, never from labels or models.
EXCLUDE_SECONDS = {
    "instructorA_good1.MOV": [
        (0, 3),
        (25, 27),
        (31, 33),
        (44, 47),
        (56, 57),
        (61, 65),
        (69, 84),
    ],
    "instructorA_bad1.MOV": [(7, 9)],
}
KEY_LANDMARKS = [11, 12, 23, 24]  # shoulders and hips (knees often hidden)
EDGE = 0.03  # a key landmark within 3% of the border counts as out of frame


def inside_time_ranges(d):
    """False for frames inside an excluded time range (time = frame / fps)."""
    ok = np.ones(len(d.meta), bool)
    for video, ranges in EXCLUDE_SECONDS.items():
        seconds = d.meta.frame_idx.values / FPS[video]
        is_video = d.meta.video.values == video
        for start, end in ranges:
            ok &= ~(is_video & (seconds >= start) & (seconds < end))
    return ok


def cleaning_mask(d, vis_thr=0.5, jump_thr=25.0):
    """Label-free filter -> (keep mask, per-video report, in-range mask)."""
    m = d.meta
    in_range = inside_time_ranges(d)
    no_pose = np.isnan(d.angle)
    visibility = np.nan_to_num(d.mp[:, KEY_LANDMARKS, 2], nan=0)
    low_vis = visibility.min(axis=1) < vis_thr
    xy = d.mp[:, KEY_LANDMARKS, :2]
    near_edge = ((xy < EDGE) | (xy > 1 - EDGE)).any(axis=(1, 2))
    # angle jump compared with the previous sampled frame of the same video
    jump = np.zeros(len(m), bool)
    same_video = m.video.values[1:] == m.video.values[:-1]
    change = np.nan_to_num(np.abs(np.diff(d.angle)), nan=0)
    jump[1:] = same_video & (change > jump_thr)
    keep = in_range & ~(no_pose | low_vis | near_edge | jump)
    # every dropped frame is counted once, under the first rule that hit it
    report = (
        pd.DataFrame(
            {
                "video": m.video,
                "frames": 1,
                "outside_time_range": ~in_range,
                "no_detection": in_range & no_pose,
                "low_visibility": in_range & ~no_pose & low_vis,
                "near_edge": in_range & ~no_pose & ~low_vis & near_edge,
                "angle_jump": in_range
                & ~no_pose
                & ~low_vis
                & ~near_edge
                & jump,
                "kept": keep,
            }
        )
        .groupby("video")
        .sum()
    )
    report["pct_dropped"] = 100 * (1 - report.kept / report.frames)
    return keep, report, in_range
