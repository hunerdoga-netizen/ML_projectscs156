# Can ML fix my tango posture? Pipeline 2

Pipeline 2 of my CS156 tango-posture project. It asks whether a **single angle**, a **whole skeleton**, or **raw pixels** is the best input for detecting good, arching and slouching posture, and tests each one on clips, outfits and partners it has not seen.

The full write-up is `pipeline2.ipynb` (executed, with all outputs) and its PDF `final2_assignment2.pdf`.

## What is in this repository

| Path | What it is |
|---|---|
| `pipeline2.ipynb` | The notebook: text, math, and the main code. Run it top to bottom. |
| `final2_assignment2.pdf` | PDF export of the notebook (plotting code hidden, listed in Appendix A). |
| `src/` | Helper code the notebook imports (see below). |
| `cache/` | Saved features per video (`*_mp.npy` MediaPipe landmarks, `*_kp.npy` Keypoint R-CNN people, `*_res_imagenet.npy` and `*_res_random.npy` ResNet-18 features, ...), the results table, and cached frame images in `cache/frames/`. |
| `figures/` | Every figure in the notebook. |
| `requirements.txt` | Python packages (Python 3.11). |

### `src/`
| File | Purpose |
|---|---|
| `config.py` | Paths, video list and labels, frame rates, constants. |
| `data.py` | Loads the cache, normalizes skeletons, builds the feature sets for conditions A to F. |
| `experiments.py` | Confusion matrix, accuracy and macro F1 helpers. |
| `analysis.py` | MediaPipe vs. Keypoint R-CNN agreement, detection rates. |
| `report.py` | Tables for the pretraining gain and detailed results. |
| `figures.py`, `viz.py` | Plots and skeleton drawing. |
| `frames.py` | Reads every 5th frame of a video, rotated upright. |
| `models.py`, `extract_all.py` | Feature extraction (the script that produced `cache/`, about 50 minutes on CPU). |
| `follower.py`, `render_video.py` | Renders skeleton overlay videos for checking the follower choice by eye. |

The core of the method lives in the notebook itself: the splits, `cleaning_mask`, `follower_leftmost`, the scikit-learn pipeline, `bootstrap_ci`, `run_experiment` (with the check that no video is in both train and test), `run_grid` and `grad_cam`.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name pipeline2

# run the notebook (about 15 seconds, reads only cache/)
jupyter nbconvert --to notebook --execute --inplace pipeline2.ipynb
```

In Jupyter or VS Code pick the `pipeline2` kernel and choose Restart and Run All.

Optional:
- **Re-extract the features** (needs the original `.MOV` files, which are private and not in this repository): put them in `raw_videos/` under their original names (for example `instructorA_good1.MOV`), set `RUN_EXTRACTION = True` in the notebook, or run `python -m src.extract_all`.
- **Export the PDF**: cells tagged `hide-input` lose their code in the PDF, e.g. `jupyter nbconvert --to webpdf pipeline2.ipynb --TagRemovePreprocessor.enabled=True --TagRemovePreprocessor.remove_input_tags='["hide-input"]'`.

## Main result (leave-one-video-out, good vs. arch, macro F1)

Angle 0.44, MediaPipe skeleton 0.44, Keypoint R-CNN 0.29, ResNet-18 (ImageNet) 0.14, ResNet-18 (random) 0.10. Within the same videos the ranking reverses (ResNet-18 0.75), which shows the pixel model recognizes the clip, not the posture. Details, confidence intervals and caveats are in the notebook.

Consent: both instructors agreed to the use of their footage (see Pipeline 1).
