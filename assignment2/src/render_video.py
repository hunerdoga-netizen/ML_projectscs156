"""Render annotated MP4s (sampled frames, played at real-time speed) from cached
skeletons."""

import sys, cv2, numpy as np
from .config import CACHE, MAX_PEOPLE, ROOT
from .frames import read_frames
from .follower import select_followers
from .viz import draw_mp, draw_kp


def render(video):
    """Write videos/<name>_skeleton.mp4 with MediaPipe (yellow), R-CNN people
    (red) and follower (green)."""
    s = CACHE / video.replace(".MOV", "")
    mp_, ang, kp, n = [
        np.load(f"{s}_{k}.npy") for k in ["mp", "angle", "kp", "npeople"]
    ]
    # Follower per frame: leftmost person first, then nearest hip (follower.py).
    fol = select_followers(kp)
    out = None
    for t, (i, rgb) in enumerate(read_frames(video)):
        img = cv2.resize(rgb, (540, 960))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        # MediaPipe skeleton in yellow; R-CNN people in red, follower in green.
        draw_mp(img, mp_[t], (0, 255, 255))
        for p in range(MAX_PEOPLE):
            if not np.isnan(kp[t, p, 0, 0]):
                draw_kp(
                    img,
                    kp[t, p],
                    (0, 255, 0) if p == fol[t] else (0, 0, 255),
                    6 if p == fol[t] else 2,
                )
        cv2.putText(
            img,
            f"{video} f{i} angle={ang[t]:.0f} people={n[t]}",
            (8, 28),
            0,
            0.6,
            (255, 255, 255),
            2,
        )
        # Open the video writer on the first frame (6 fps = real time).
        if out is None:
            out = cv2.VideoWriter(
                str(
                    ROOT
                    / "videos"
                    / (video.replace(".MOV", "") + "_skeleton.mp4")
                ),
                cv2.VideoWriter_fourcc(*"mp4v"),
                6,
                (540, 960),
            )
        out.write(img)
    out.release()


if __name__ == "__main__":
    for v in sys.argv[1:]:
        render(v)
        print("rendered", v)
