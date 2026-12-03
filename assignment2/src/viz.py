"""Skeleton drawing helpers."""

import cv2, numpy as np
import mediapipe as mp

COCO_EDGES = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
]


def draw_mp(img, lm, color=(0, 255, 255)):
    """Draw a MediaPipe 33-landmark skeleton (normalized coords) on img in
    place."""
    if np.isnan(lm).any():
        return img
    h, w = img.shape[:2]
    for a, b in mp.solutions.pose.POSE_CONNECTIONS:
        cv2.line(
            img,
            (int(lm[a, 0] * w), int(lm[a, 1] * h)),
            (int(lm[b, 0] * w), int(lm[b, 1] * h)),
            color,
            4,
        )
    return img


def draw_kp(img, kp, color, thick=4):
    """Draw one COCO-17 skeleton (normalized coords) on img in place."""
    h, w = img.shape[:2]
    for a, b in COCO_EDGES:
        cv2.line(
            img,
            (int(kp[a, 0] * w), int(kp[a, 1] * h)),
            (int(kp[b, 0] * w), int(kp[b, 1] * h)),
            color,
            thick,
        )
    return img
