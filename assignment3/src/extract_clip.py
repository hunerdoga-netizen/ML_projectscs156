"""Extract CLIP ViT-B/32 image embeddings for every cached frame.

Reads the same every-5th frames as Pipeline 2 (indices in cache/*_idx.npy),
saves one cache/<video>_clip.npy per video right after finishing it (a crash
loses nothing), and finally embeds the text prompts of src/clip_prompts.py.

Usage: python -m src.extract_clip
"""

import numpy as np
import open_clip
import torch
from PIL import Image

from .clip_prompts import PROMPTS
from .config import CACHE, VIDEOS
from .frames import read_frames

MODEL, WEIGHTS = "ViT-B-32-quickgelu", "openai"


def pad_to_square(rgb):
    """Pad a portrait frame with black so the whole body stays in view.

    CLIP's default preprocessing center-crops, which would cut off the
    head or the feet of a 1080x1920 portrait frame.
    """
    height, width = rgb.shape[:2]
    side = max(height, width)
    square = np.zeros((side, side, 3), np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top : top + height, left : left + width] = rgb
    return Image.fromarray(square)


def main():
    """Embed all frames of all videos, then all text prompts."""
    torch.manual_seed(0)
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL, pretrained=WEIGHTS
    )
    model.eval()
    for video in VIDEOS:
        stem = video.replace(".MOV", "")
        out_file = CACHE / f"{stem}_clip.npy"
        if out_file.exists():
            print("skip", video)
            continue
        wanted = np.load(CACHE / f"{stem}_idx.npy")
        vectors = []
        for _, rgb in read_frames(video, wanted):
            image = preprocess(pad_to_square(rgb))[None]
            with torch.no_grad():
                vectors.append(model.encode_image(image)[0].numpy())
        assert len(vectors) == len(wanted), (video, len(vectors), len(wanted))
        np.save(out_file, np.array(vectors, np.float32))
        print("done", video, len(vectors), flush=True)
    # Text side: one embedding per prompt (4 wordings x 3 classes).
    tokenizer = open_clip.get_tokenizer(MODEL)
    texts = [t for group in PROMPTS.values() for t in group]
    with torch.no_grad():
        text_emb = model.encode_text(tokenizer(texts)).numpy()
    np.savez(CACHE / "clip_text.npz", texts=np.array(texts), emb=text_emb)
    scale = model.logit_scale.exp().item()
    (CACHE / "clip_logit_scale.txt").write_text(f"{scale:.4f}")
    print("text done; logit scale", scale)


if __name__ == "__main__":
    main()
