"""Full feature extraction for every sampled frame; saves per video (resumable)
to cache/*.npy."""

import time, numpy as np
from datetime import datetime
from .config import CACHE, VIDEOS
from .frames import sampled_indices, read_frames
from .models import MediaPipeExtractor, KeypointRCNN, ResNetFeatures


def log(msg):
    """Append a timestamped line to cache/progress.log."""
    with open(CACHE / "progress.log", "a") as f:
        f.write(f"{datetime.now():%H:%M:%S} {msg}\n")


def main():
    """Extract MediaPipe, Keypoint R-CNN (all people) and ResNet-18 features for
    all videos."""
    # Load the four models once. They are reused for every frame.
    CACHE.mkdir(exist_ok=True)
    mpx, kr, ri, rr = (
        MediaPipeExtractor(),
        KeypointRCNN("cpu"),
        ResNetFeatures(True),
        ResNetFeatures(False),
    )
    # Count frames first so the log can print an ETA.
    total = sum(len(sampled_indices(v)) for v in VIDEOS)
    done = 0
    t0 = time.time()
    log(f"START {total} frames over {len(VIDEOS)} videos")
    for v in VIDEOS:
        stem = CACHE / v.replace(".MOV", "")
        # A video with a _done.flag is already extracted: skip it (resumable).
        if (CACHE / (stem.name + "_done.flag")).exists():
            done += len(sampled_indices(v))
            log(f"skip {v} (cached)")
            continue
        # One list per feature. Each list gets one entry per sampled frame.
        R = {
            k: []
            for k in [
                "idx",
                "mp",
                "angle",
                "kp",
                "kpscore",
                "npeople",
                "res_imagenet",
                "res_random",
            ]
        }
        # Every 5th frame, rotated upright (see frames.py).
        for i, rgb in read_frames(v):
            # MediaPipe, Keypoint R-CNN (all people), two ResNets (512 each).
            lm, a = mpx(rgb)
            kp, sc, n = kr(rgb)
            for k, x in zip(R, [i, lm, a, kp, sc, n, ri(rgb), rr(rgb)]):
                R[k].append(x)
            done += 1
            # Write a progress line every 25 frames.
            if done % 25 == 0:
                el = time.time() - t0
                eta = el / done * (total - done)
                log(
                    f"{v} frame {len(R['idx'])} | {done}/{total} | "
                    f"elapsed {el / 60:.1f} min | ETA {eta / 60:.1f} min"
                )
        # Save one .npy file per feature, then mark the video as done.
        for k, x in R.items():
            np.save(f"{stem}_{k}.npy", np.array(x))
        (CACHE / (stem.name + "_done.flag")).write_text(str(len(R["idx"])))
        log(f"DONE {v}: {len(R['idx'])} frames")
    log(f"ALL DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
