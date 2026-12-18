"""Make training-only synthetic defects on actual IMG_7289 video texture.

All sampled frames come from one clip. No frame from this clip is used for
validation or test, and the output stays separate from the deployed dataset.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from synth_greige_10 import CLASSES, DESIGN_ADDITIONS, defect

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "real_greige_samples/IMG_7289_2026-12-17/frames_unreviewed"
OUTPUT = ROOT / "data/synthetic_img7289"
SIZE = 256


def clean_patch(image, rng):
    """Pick an interior patch, rejecting the dark opening and frame hardware."""
    w, h = image.size
    for _ in range(120):
        x = int(rng.integers(260, w - SIZE - 100))
        y = int(rng.integers(450, h - SIZE - 150))
        patch = image.crop((x, y, x + SIZE, y + SIZE))
        gray = np.asarray(patch.convert("L"), dtype=np.uint8)
        if np.quantile(gray, 0.01) < 65 or gray.std() > 38:
            continue
        return patch, x, y
    raise RuntimeError("Could not find a safe fabric patch in frame")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"output is not empty: {args.output}")
    frames = sorted(FRAMES.glob("*.jpg"))[::2]
    if not frames:
        parser.error("sampled video frames are missing")
    rng = np.random.default_rng(args.seed)
    rows = []
    for label in ("defect_free",) + CLASSES + DESIGN_ADDITIONS:
        folder = args.output / "train" / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            source = frames[i % len(frames)]
            with Image.open(source) as opened:
                patch, x, y = clean_patch(opened.convert("RGB"), rng)
            pixels = np.asarray(patch, dtype=np.float32) / 255
            if label != "defect_free":
                pixels = defect(pixels, label, rng)
            result = Image.fromarray((pixels * 255).astype(np.uint8), "RGB")
            if rng.random() < 0.15:
                result = result.filter(ImageFilter.GaussianBlur(0.3))
            name = f"img7289_{i:04d}.jpg"
            result.save(folder / name, quality=94, subsampling=0)
            rows.append((f"train/{label}/{name}", label,
                         str(source.relative_to(ROOT)), x, y, SIZE, args.seed,
                         "IMG_7289_one_clip_train_only"))
        print(label, args.per_class, flush=True)
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("path", "label", "source", "crop_x", "crop_y", "crop_side", "seed", "source_group"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} training images to {args.output}", flush=True)


if __name__ == "__main__":
    main()
