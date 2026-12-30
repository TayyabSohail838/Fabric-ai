"""Create reviewed fabric crops and training-only synthetic controls."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from synth_greige_10 import SIZE, defect
from train_greige_mixed import ROOT

ANNOTATIONS = ROOT / "real_greige_samples/holes_2026-12-29/annotations.csv"
DATASET = ROOT / "experiments/holes_2026-12-29/dataset"


def crop(image, x, y, scale):
    side = round(min(image.size) * scale)
    left = max(0, min(round(x * image.width - side / 2), image.width - side))
    top = max(0, min(round(y * image.height - side / 2), image.height - side))
    return image.crop((left, top, left + side, top + side)).resize(
        (SIZE, SIZE), Image.Resampling.LANCZOS
    )


def opening(texture, rng, faint=False):
    """Draw an irregular hole with an interior, directional rim and loose yarn."""
    x, y = rng.uniform(22, SIZE - 22, 2)
    radius = np.exp(rng.uniform(np.log(1.25), np.log(7 if faint else 15)))
    aspect = rng.uniform(.32, 1)
    rotation = rng.uniform(0, 2 * np.pi)
    cosine, sine = np.cos(rotation), np.sin(rotation)
    light_x, light_y = cosine * radius * .28, sine * radius * .28
    points = []
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        roughness = rng.uniform(.77, 1.18)
        dx = radius * roughness * np.cos(angle)
        dy = radius * aspect * roughness * np.sin(angle)
        points.append((x + cosine * dx - sine * dy, y + sine * dx + cosine * dy))

    def mask(dx, dy, blur):
        layer = Image.new("L", (SIZE, SIZE))
        ImageDraw.Draw(layer).polygon([(px + dx, py + dy) for px, py in points], fill=255)
        return np.asarray(layer.filter(ImageFilter.GaussianBlur(float(blur))), np.float32) / 255

    core = mask(0, 0, rng.uniform(.35, .85))
    rim = mask(light_x, light_y, max(.8, radius * .16))
    shadow = mask(-light_x, -light_y, max(.8, radius * .2))
    fabric = texture * (1 + .23 * rim - .35 * shadow)[..., None]
    depth = rng.uniform(.35, .81) if faint else rng.uniform(.06, .67)
    interior = texture.mean(axis=(0, 1)) * depth
    interior = interior + rng.normal(0, .019, core.shape)[..., None]
    fabric = fabric * (1 - core[..., None]) + interior * core[..., None]
    if radius > 3:
        fibres = Image.new("L", (SIZE, SIZE))
        draw = ImageDraw.Draw(fibres)
        for index in rng.integers(0, len(points), size=rng.integers(2, 7)):
            px, py = points[index]
            length = rng.uniform(-.55, 1.05)
            draw.line([(px, py), (px + (px - x) * length, py + (py - y) * length)],
                      fill=int(rng.integers(80, 210)), width=1)
        alpha = np.asarray(fibres.filter(ImageFilter.GaussianBlur(.38))) / 255
        fabric = fabric * (1 - alpha[..., None]) + np.minimum(texture + .21, 1) * alpha[..., None]
    return np.clip(fabric, 0, 1)


def surface_mark(texture, label, rng):
    """Vary lighting or colour while keeping the underlying weave intact."""
    y, x = np.mgrid[:SIZE, :SIZE]
    cx, cy = rng.uniform(20, SIZE - 20, 2)
    if label == "oil_stain":
        radius = np.exp(rng.uniform(np.log(2), np.log(15)))
        tilt = rng.uniform(-.65, .65)
        dx, dy = x - cx, y - cy - tilt * (x - cx)
        distance = (dx / radius) ** 2 + (dy / (radius * rng.uniform(.55, 1.3))) ** 2
        mask = np.exp(-distance * .72)[..., None]
        tint = np.array([.83, .71, .61]) * rng.uniform(.83, 1.03)
        return np.clip(texture * (1 + (tint - 1) * mask), 0, 1)
    band_y = cy + rng.uniform(-.2, .2) * (x - cx)
    fade = np.exp(-((y - band_y) / rng.uniform(8, 36)) ** 2)
    if label == "weft_bar":
        threads = np.cos((y - band_y) * rng.uniform(.75, 2.1))
        fade = fade * (1 + .20 * threads)
        return np.clip(texture * (1 + fade[..., None] * rng.uniform(-.19, -.06)), 0, 1)
    return np.clip(texture * (1 + fade[..., None] * rng.uniform(-.11, .10)), 0, 1)


def prepare(raw, out, hard_examples=False):
    rng = np.random.default_rng(1229)
    with ANNOTATIONS.open(newline="", encoding="utf-8") as stream:
        annotations = list(csv.DictReader(stream))
    group_splits = {}
    for row in annotations:
        for key in (row["source"], row["group"]):
            if group_splits.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Source or capture group crosses splits: {key}")

    out.mkdir(parents=True, exist_ok=False)
    rows, textures = [], []

    def save(image, name, label, split, group, source, view):
        path = out / split / label / (name + ".jpg")
        path.parent.mkdir(exist_ok=True, parents=True)
        image.save(path, quality=94, subsampling=0)
        rows.append((path.relative_to(out).as_posix(), label, split, group, source, view))

    full_train = {"IMG_7765", "IMG_7766", "IMG_7767", "IMG_7771", "IMG_7773",
                  "IMG_7774", "IMG_7775", "IMG_7762_06", "IMG_7762_08", "IMG_7762_11"}
    full_seen = set()
    for index, row in enumerate(annotations):
        source, split, group, label = (row[key] for key in ("source", "split", "group", "label"))
        x, y = float(row["x"]), float(row["y"])
        with Image.open(raw / (source + ".jpg")) as opened:
            image = opened.convert("RGB")
        is_hole = label == "hole"
        scales = ((.23, .50) if is_hole else (.25,)) if split != "train" else (
            (.16, .27, .48, .73) if is_hole else (.18, .34)
        )
        for j, scale in enumerate(scales):
            jitter = rng.uniform(-.22, .22, 2) * scale if split == "train" and is_hole else (0, 0)
            patch = crop(image, x + jitter[0], y + jitter[1], scale)
            save(patch, f"{source}_{index}_{j}", label, split, group, source,
                 ("detail" if j == 0 else "wide") if is_hole else "control")
        if is_hole and source not in full_seen and (split != "train" or source in full_train):
            full_seen.add(source)
            full = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            save(full, f"{source}_full", label, split, group, source, "full")
        if split == "train" and not is_hole:
            for scale in (.10, .18, .24):
                textures.append((crop(image, x, y, scale), group, source))

    for label, count in (("hole", 240), ("oil_stain", 120), ("weft_bar", 120), ("defect_free", 120)):
        for index in range(count):
            base, group, source = textures[index % len(textures)]
            if rng.random() < .5:
                base = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if rng.random() < .5:
                base = base.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            texture = np.asarray(base, np.float32) / 255
            texture = np.clip(texture * rng.uniform(.77, 1.22) + rng.uniform(-.025, .025), 0, 1)
            if label == "hole":
                result = opening(texture, rng)
            elif label == "defect_free":
                result = texture
            else:
                rendered = defect(texture, label, rng)
                result = texture + rng.uniform(.32, 1) * (rendered - texture)
            image = Image.fromarray(np.uint8(result * 255))
            if rng.random() < .35:
                image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.15, .65)))
            save(image, f"synthetic_{label}_{index:04d}", label, "train", group, source, "synthetic")

    if hard_examples:
        for index in range(180):
            base, group, source = textures[index % len(textures)]
            base = base.rotate(float(rng.uniform(-8, 8)), Image.Resampling.BICUBIC)
            base = base.crop((20, 20, SIZE - 20, SIZE - 20)).resize((SIZE, SIZE))
            base = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if index % 2 else base
            texture = np.clip(np.asarray(base, np.float32) / 255 * rng.uniform(.74, 1.15), 0, 1)
            blur = float(rng.uniform(.15, .75))
            for label in ("hole", "oil_stain", "weft_bar", "defect_free"):
                pixels = (opening(texture, rng, faint=index % 5 != 0) if label == "hole"
                          else surface_mark(texture, label, rng))
                rendered = Image.fromarray(np.uint8(pixels * 255)).filter(ImageFilter.GaussianBlur(blur))
                save(rendered, f"hard_{label}_{index:04d}", label, "train", group, source, "synthetic_hard")

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "label", "split", "group", "source", "view"))
        writer.writerows(rows)
    print(out, Counter((row[2], row[-1]) for row in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "tmp/holes_drive")
    parser.add_argument("--out", type=Path, default=DATASET)
    parser.add_argument("--hard-examples", action="store_true")
    args = parser.parse_args()
    prepare(args.raw, args.out, args.hard_examples)
