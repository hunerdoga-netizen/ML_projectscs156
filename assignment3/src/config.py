"""Shared paths, constants and seeds for Pipeline 3 (same videos as Pipeline 2)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The original .MOV files are not in the repository (private footage). Put
# them in a folder called `raw_videos/` next to this file only if you want to
# re-run the CLIP extraction (RUN_EXTRACTION = True). Locally they sit in the
# parent project folder, which is used when `raw_videos/` does not exist.
VIDEO_DIR = ROOT / "raw_videos"
if not VIDEO_DIR.exists():
    VIDEO_DIR = ROOT.parent
CACHE = ROOT / "cache"
FIGS = ROOT / "figures"
SEED = 0
STEP = 5  # every 5th frame, matching the Pipeline 1 CSV density
MAX_PEOPLE = 8  # padding size for Keypoint R-CNN detections
SCORE_THR = 0.8
VIDEOS = {  # file -> (label 0 good / 1 arch / 2 slouch)
    "instructorA_good1.MOV": 0,
    "instructorB_good1.MOV": 0,
    "instructorB_good1_tightclothes.MOV": 0,
    "instructorB_good2_tightclothes.MOV": 0,
    "instructorA_bad1.MOV": 1,
    "instructorB_bad1.MOV": 1,
    "instructorB_bad1_tightclothes.MOV": 1,
    "instructorBslouching1_tightclothes.MOV": 2,
}
# COCO-17 index -> MediaPipe-33 index
# Frames per second of each clip (read once from the .MOV files). The cleaning
# step turns frame numbers into seconds with these.
FPS = {
    "instructorA_good1.MOV": 29.998204417133852,
    "instructorB_good1.MOV": 29.88075754033201,
    "instructorB_good1_tightclothes.MOV": 29.772144258337107,
    "instructorB_good2_tightclothes.MOV": 29.423387821088557,
    "instructorA_bad1.MOV": 29.997994786444757,
    "instructorB_bad1.MOV": 29.844491011359878,
    "instructorB_bad1_tightclothes.MOV": 29.696245519149738,
    "instructorBslouching1_tightclothes.MOV": 29.50712297363681,
}
# Fixed order of the videos for fold assignment and bootstrap draws. Both
# depend on the order of the group labels, so a fixed order keeps every result
# the same on every machine (and the same as before the videos were renamed).
VIDEO_ORDER = [
    "instructorA_bad1.MOV",
    "instructorB_bad1.MOV",
    "instructorA_good1.MOV",
    "instructorB_good1.MOV",
    "instructorBslouching1_tightclothes.MOV",
    "instructorB_bad1_tightclothes.MOV",
    "instructorB_good1_tightclothes.MOV",
    "instructorB_good2_tightclothes.MOV",
]
COCO_TO_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
