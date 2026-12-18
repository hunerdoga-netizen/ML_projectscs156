"""Small tests of the core functions (run: python -m pytest tests -q)."""

import numpy as np
import pandas as pd

from src.config import VIDEOS
from src.core import (
    ZeroShotCLIP,
    angle_at,
    get_splits,
    search_threshold,
    signed_trunk_lean,
)
from src.data import INSTRUCTOR, OUTFIT


def landmarks(nose_x, shoulder_x):
    """One frame: hips at (0, 0), shoulders 1 unit above, nose at nose_x."""
    xy = np.zeros((1, 33, 2))
    xy[0, 11:13] = [shoulder_x, -1.0]  # y points down, so -1 is above
    xy[0, 0] = [nose_x, -1.2]
    return xy


def test_hip_angle_right_angle_and_straight_line():
    shoulder, hip = np.array([[0.0, 1.0]]), np.array([[0.0, 0.0]])
    knee_right_angle = np.array([[1.0, 0.0]])
    knee_straight = np.array([[0.0, -1.0]])
    assert np.isclose(angle_at(shoulder, hip, knee_right_angle), 90.0, atol=0.1)
    assert np.isclose(angle_at(shoulder, hip, knee_straight), 180.0, atol=0.1)


def test_trunk_lean_sign_for_both_facing_directions():
    # facing right (nose x > 0): shoulders right of hips = forward lean
    assert signed_trunk_lean(landmarks(0.5, 0.5))[0] > 0
    assert signed_trunk_lean(landmarks(0.5, -0.5))[0] < 0
    # facing left (nose x < 0): shoulders left of hips = forward lean
    assert signed_trunk_lean(landmarks(-0.5, -0.5))[0] > 0
    assert signed_trunk_lean(landmarks(-0.5, 0.5))[0] < 0
    assert np.isclose(signed_trunk_lean(landmarks(0.5, 0.0))[0], 0.0)


def test_splits_never_share_a_video():
    rows = []
    for video in VIDEOS:
        for k in range(10):
            rows.append(
                {
                    "video": video,
                    "instructor": INSTRUCTOR[video],
                    "outfit": OUTFIT[video],
                    "group_block": f"{video}#{k // 2}",
                }
            )
    meta = pd.DataFrame(rows)
    for name in ["LOVO", "sweater→tight", "tight→sweater", "A→B", "B→A"]:
        for train, test in get_splits(name, meta):
            assert len(test) > 0
            assert not set(meta.video[train]) & set(meta.video[test]), name
    # the 3-class blocks split groups by "video#block", not by video
    for train, test in get_splits("blocks5", meta):
        assert not set(meta.group_block[train]) & set(meta.group_block[test])


def test_threshold_search_finds_the_cut_on_a_toy_set():
    x = np.array([100, 110, 120, 130, 160, 165, 170, 175], float)
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])  # arch = small angle
    cut, arch_below = search_threshold(x, y)
    assert arch_below
    assert 130 < cut <= 160
    assert 0.0 == ((x < cut).astype(int) != y).sum()


def test_zero_shot_picks_the_most_similar_prompt():
    class_emb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    images = np.array([[0.9, 0.1, 0.0], [0.1, 2.0, 0.1], [0.0, 0.2, 5.0]])
    model = ZeroShotCLIP(class_emb, [0, 1, 2]).fit(images, None)
    assert list(model.predict(images)) == [0, 1, 2]
    # restricting to two classes only ever returns those two
    two = ZeroShotCLIP(class_emb, [0, 1]).fit(images, None)
    assert set(two.predict(images)) <= {0, 1}
