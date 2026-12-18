"""Frame reading helpers."""

import cv2
from .config import VIDEO_DIR, STEP


def sampled_indices(video):
    """Return 0-based indices of the frames sampled (every STEP-th, as in
    Pipeline 1)."""
    cap = cv2.VideoCapture(str(VIDEO_DIR / video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return list(range(STEP - 1, n, STEP))


def read_frames(video, wanted=None):
    """Yield (frame_index, RGB image) for sampled frames, optionally restricted
    to `wanted`."""
    cap = cv2.VideoCapture(str(VIDEO_DIR / video))
    i = 0
    cap.set(
        cv2.CAP_PROP_ORIENTATION_AUTO, 1
    )  # honor rotation metadata (5 of 8 videos are tagged 90 deg)
    wanted = None if wanted is None else set(wanted)
    while True:
        if not cap.grab():
            break
        # Keep every STEP-th frame, as Pipeline 1 did.
        if i % STEP == STEP - 1 and (wanted is None or i in wanted):
            ok, bgr = cap.retrieve()
            if ok:
                yield i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
