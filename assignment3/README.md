# Can ML fix my tango posture? Part 3: Heuristics, boosted trees, or CLIP?

Pipeline 3 (final pipeline) of my CS156 tango-posture project. It answers my professor's feedback on [Pipeline 2](../assignment2): (1) what does XGBoost do with several data sources at once, (2) can CLIP label the frames directly, and (3) does a simple threshold on the hip angle already work? All 12 conditions are compared on the same 8 videos with the same grouped splits.

The full write-up is `pipeline3.ipynb` (executed, with all outputs) and its PDF `final_assignment3.pdf`.

## What is in this repository

| Path | What it is |
|---|---|
| `pipeline3.ipynb` | The notebook: text, math, and the main code. Run it top to bottom. |
| `final_assignment3.pdf` | PDF export of the notebook (plotting code hidden, listed in Appendix A). |
| `tests/test_core.py` | Unit tests of the core functions (`python -m pytest tests -q`). |
| `live_posture.py` | Live webcam posture check using the trunk-lean threshold (Section 8). |
| `src/` | Helper code the notebook imports (see below). |
| `cache/` | Saved features per video (`*_mp.npy` MediaPipe landmarks, `*_angle.npy`, `*_res_imagenet.npy` / `*_res_random.npy` ResNet-18 features, `*_clip.npy` CLIP embeddings), the CLIP text embeddings (`clip_text.npz`) and the Pipeline 2 results table. |
| `figures/` | Every figure in the notebook (`live_demo.png` is the screenshot of the live demo). |
| `requirements.txt` | Python packages (Python 3.11). |

### `src/`
| File | Purpose |
|---|---|
| `config.py` | Paths, video list and labels, frame rates, constants. |
| `data.py` | Loads the cache, normalizes skeletons. |
| `core.py` | The core functions: hip angle, signed trunk lean, splits, threshold search, CLIP zero-shot (printed in the notebook, imported by the tests). |
| `cleaning.py` | The label-free frame cleaning (reused from Pipeline 2). |
| `experiments.py` | Confusion matrix and macro F1 helpers, split order. |
| `clip_prompts.py` | The 12 text prompts (4 wordings x good / arch / slouch). |
| `extract_clip.py`, `frames.py` | Embeds every cached frame with CLIP ViT-B/32 (needs the videos). |
| `figures3.py` | Plotting code (hidden in the PDF, listed in Appendix A). |

The core of the method is shown in the notebook: the splits, the trunk-lean formula, the threshold search and the CLIP zero-shot function (defined once in `src/core.py` and printed in the notebook), the XGBoost pipeline, `run_experiment` (with the check that no video is in both train and test) and `run_grid`.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS only: XGBoost needs the OpenMP library
brew install libomp

# run the notebook (about 1 minute, reads only cache/)
jupyter nbconvert --to notebook --execute --inplace pipeline3.ipynb
```

In Jupyter or VS Code pick a Python 3 kernel and choose Restart and Run All.

Run the unit tests (about 1 second):

```bash
python -m pytest tests -q
```

Optional:
- **Re-embed the frames with CLIP** (needs the original `.MOV` files, which are private and not in this repository): put them in `raw_videos/` under their original names (for example `instructorA_good1.MOV`) and run `python -m src.extract_clip` (about 4 minutes on a laptop CPU).
- **Live demo**: `python live_posture.py` (webcam, press `q` to quit). Stand side-on with shoulders, hips and the left knee in view.
- **Export the PDF**: cells tagged `hide-input` lose their code in the PDF, e.g. `jupyter nbconvert --to webpdf pipeline3.ipynb --TagRemovePreprocessor.enabled=True --TagRemovePreprocessor.remove_input_tags='["hide-input"]'`.

## Main result (leave-one-video-out, good vs. arch, macro F1)

Fixed hip-angle rule (angle < 160° is not good) 0.55, hip-angle threshold learned on training folds 0.52, angle + logistic regression 0.44, MediaPipe skeleton 0.44, CLIP zero-shot 0.35, XGBoost on all sources 0.23, CLIP linear probe 0.21, ResNet-18 (ImageNet) 0.14; the majority baseline is 0.40. Inside the same videos (optimistic 3-class time blocks) the pixel-based models reach 0.69 to 0.75, which shows they recognize the clip, not the posture. Details, confidence intervals and caveats are in the notebook.

Consent: both instructors agreed to the use of their footage (see Pipeline 1).
