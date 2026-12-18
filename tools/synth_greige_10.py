"""Generate a separate, reproducible greige woven-fabric classification set.

Uses only real clean images in data/train/defect_free as texture sources. The
validation and test folders are never read or modified. These are synthetic
training examples; review them against mill photos before using them in a model.

    python tools/synth_greige_10.py --per-class 200
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
CLASSES = (
    "hole", "broken_end", "broken_pick", "slub", "knot", "oil_stain",
    "double_weft", "foreign_fibre", "weft_bar", "reed_mark",
)
DESIGN_ADDITIONS = ("snag", "neps", "float", "thin_place", "crease_mark")
SIZE = 256


def smooth(mask: Image.Image, radius: float = 0.8) -> np.ndarray:
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255


def stroke(points, width=3, blur=0.7):
    m = Image.new("L", (SIZE, SIZE))
    ImageDraw.Draw(m).line(points, fill=255, width=width, joint="curve")
    return smooth(m, blur)


def ellipse(box, blur=0.8):
    m = Image.new("L", (SIZE, SIZE))
    ImageDraw.Draw(m).ellipse(box, fill=255)
    return smooth(m, blur)


def multiply(a, m, factor):
    return np.clip(a * (1 + m[..., None] * (factor - 1)), 0, 1)


def blend(a, m, colour, strength=1):
    alpha = np.clip(m * strength, 0, 1)[..., None]
    return np.clip(a * (1 - alpha) + np.asarray(colour, np.float32) * alpha, 0, 1)


def base_image(source: Path, rng: np.random.Generator):
    with Image.open(source) as original:
        im = original.convert("RGB")
    w, h = im.size
    side = min(w, h)
    # Avoid selvage, inspection frame, and white borders where possible.
    side = max(64, int(side * rng.uniform(0.55, 0.82)))
    side = min(side, w, h)
    x = int(rng.integers(max(0, int(w * 0.12)), max(int(w * 0.12) + 1, w - side + 1))) if w > side else 0
    y = int(rng.integers(max(0, int(h * 0.12)), max(int(h * 0.12) + 1, h - side + 1))) if h > side else 0
    x, y = min(x, w - side), min(y, h - side)
    im = im.crop((x, y, x + side, y + side)).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    grey = np.asarray(im.convert("L"), np.float32) / 255
    grey = (grey - grey.mean()) / max(grey.std(), 0.025)
    grey = np.clip(grey, -2, 2) * rng.uniform(0.018, 0.045)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    # Fine warp/weft structure remains visible even when the source photo is soft.
    px, py = rng.uniform(3.5, 6.5), rng.uniform(3.5, 6.5)
    warp = np.cos(2 * math.pi * xx / px + rng.uniform(0, 6))
    weft = np.cos(2 * math.pi * yy / py + rng.uniform(0, 6))
    weave = (warp * 0.55 + weft * 0.45 + warp * weft * 0.18) * rng.uniform(0.008, 0.025)
    shade = rng.uniform(0.65, 0.88)
    tint = np.array([1, rng.uniform(0.96, 0.995), rng.uniform(0.87, 0.96)], np.float32)
    light = (xx / SIZE - 0.5) * rng.uniform(-0.055, 0.055) + (yy / SIZE - 0.5) * rng.uniform(-0.055, 0.055)
    a = (shade + grey + weave + light)[..., None] * tint
    return np.clip(a, 0, 1).astype(np.float32), (x, y, side)


def defect(a, label, rng):
    cx, cy = rng.integers(75, 181, size=2)
    dark = rng.uniform(0.20, 0.52)
    light = rng.uniform(1.06, 1.16)
    if label == "hole":
        rx, ry = rng.uniform(8, 24), rng.uniform(7, 20)
        angles = np.linspace(0, 2 * math.pi, 20, endpoint=False)
        radii = rng.uniform(0.75, 1.2, 20)
        pts = [(cx + rx * r * math.cos(t), cy + ry * r * math.sin(t)) for t, r in zip(angles, radii)]
        m = Image.new("L", (SIZE, SIZE)); d = ImageDraw.Draw(m); d.polygon(pts, fill=255)
        ring = smooth(m, 3) - smooth(m, 0.5)
        a = multiply(a, np.clip(ring * 2, 0, 1), 0.72)
        a = blend(a, smooth(m, 0.8), [rng.uniform(0.05, 0.20)] * 3)
        for _ in range(8):
            t = rng.uniform(0, 2 * math.pi)
            p = (cx + rx * math.cos(t), cy + ry * math.sin(t))
            a = blend(a, stroke([p, (p[0] + rng.uniform(-13, 13), p[1] + rng.uniform(-13, 13))], 1), [0.9, 0.87, 0.78], 0.55)
    elif label in ("broken_end", "broken_pick"):
        vertical = label == "broken_end"
        offset = rng.uniform(-2, 2)
        points = [(cx + offset + rng.uniform(-1, 1), 12), (cx + offset, cy - 11), (cx + offset + rng.uniform(-1, 1), cy + 11), (cx + offset, 244)] if vertical else [(12, cy + offset), (cx - 11, cy + offset), (cx + 11, cy + offset), (244, cy + offset)]
        gap = stroke(points, int(rng.integers(4, 9)), 1)
        a = multiply(a, gap, light)
        # Interrupted yarn ends and an opening, rather than an uninterrupted stripe.
        segment = stroke([(cx, cy - 17), (cx, cy + 17)] if vertical else [(cx - 17, cy), (cx + 17, cy)], int(rng.integers(5, 9)), 0.8)
        a = multiply(a, segment, rng.uniform(1.02, 1.09))
        for sign in (-1, 1):
            p = (cx + rng.uniform(-3, 3), cy + sign * 18) if vertical else (cx + sign * 18, cy + rng.uniform(-3, 3))
            q = (p[0] + rng.uniform(-5, 5), p[1] - sign * rng.uniform(5, 11)) if vertical else (p[0] - sign * rng.uniform(5, 11), p[1] + rng.uniform(-5, 5))
            a = multiply(a, stroke([p, q], 2), dark)
    elif label == "slub":
        vertical = bool(rng.integers(2))
        length = rng.uniform(42, 90)
        pts = [(cx + rng.uniform(-2, 2), cy - length / 2), (cx, cy), (cx + rng.uniform(-2, 2), cy + length / 2)] if vertical else [(cx - length / 2, cy), (cx, cy), (cx + length / 2, cy)]
        a = multiply(a, stroke(pts, 3), dark)
        lump = ellipse((cx - rng.uniform(4, 8), cy - rng.uniform(10, 18), cx + rng.uniform(4, 8), cy + rng.uniform(10, 18)), 1.5)
        a = multiply(a, lump, rng.uniform(0.60, 0.82))
        a = multiply(a, stroke([(cx - 3, cy - 8), (cx - 3, cy + 7)], 1), 1.23)
    elif label == "knot":
        a = multiply(a, stroke([(cx - 27, cy + 3), (cx - 9, cy + 1), (cx + 8, cy - 1), (cx + 31, cy + 2)], 2, 0.9), rng.uniform(0.48, 0.76))
        a = multiply(a, ellipse((cx - 6, cy - 5, cx + 7, cy + 6), 1.1), rng.uniform(0.52, 0.74))
        a = multiply(a, stroke([(cx + 3, cy), (cx + 12, cy - 8), (cx + 17, cy - 10)], 1), rng.uniform(0.48, 0.76))
        a = multiply(a, stroke([(cx - 2, cy + 2), (cx - 9, cy + 8), (cx - 15, cy + 10)], 1), rng.uniform(0.48, 0.76))
    elif label == "oil_stain":
        yy, xx = np.mgrid[:SIZE, :SIZE]
        rx, ry = rng.uniform(15, 43), rng.uniform(12, 38)
        distance = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        noise = rng.normal(0, 0.10, (SIZE, SIZE))
        mask = np.clip((1.15 - distance + noise) * 1.4, 0, 1)
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
        a = blend(a, mask, [0.36, 0.32, 0.25], rng.uniform(0.35, 0.7))
    elif label == "double_weft":
        for shift in (-rng.uniform(3, 6), rng.uniform(3, 6)):
            pts = [(0, cy + shift), (cx, cy + shift + rng.uniform(-1, 1)), (SIZE, cy + shift)]
            a = multiply(a, stroke(pts, 2, 0.8), rng.uniform(0.67, 0.83))
        a = multiply(a, stroke([(0, cy), (SIZE, cy)], 12, 2), rng.uniform(0.9, 0.97))
    elif label == "foreign_fibre":
        pts = [(cx - 46, cy + 17), (cx - 25, cy + 7), (cx - 6, cy - 3), (cx + 12, cy - 2), (cx + 31, cy - 16), (cx + 48, cy - 21)]
        pts = [(x, y + rng.uniform(-4, 4)) for x, y in pts]
        a = blend(a, stroke(pts, int(rng.integers(2, 5)), 0.5), [0.19, 0.22, 0.22], rng.uniform(0.75, 1))
        for _ in range(3):
            i = int(rng.integers(1, len(pts) - 1)); x, y = pts[i]
            a = blend(a, stroke([(x, y), (x + rng.uniform(-12, 12), y + rng.uniform(-12, 12))], 1), [0.20, 0.22, 0.21], 0.7)
    elif label == "weft_bar":
        yy = np.arange(SIZE)[:, None]
        half = rng.uniform(8, 22)
        mask = np.clip((half + 2 - np.abs(yy - cy)) / 3, 0, 1).repeat(SIZE, axis=1)
        mask *= rng.uniform(0.65, 0.95)
        a = multiply(a, mask, rng.uniform(0.76, 0.91) if rng.random() < 0.7 else 1.18)
        for shift in np.arange(-half, half, rng.uniform(4, 7)):
            a = multiply(a, stroke([(0, cy + shift), (SIZE, cy + shift)], 1), 0.9)
    elif label == "reed_mark":
        for shift in (-9, -4, 4, 9):
            a = multiply(a, stroke([(cx + shift, 0), (cx + shift + rng.uniform(-1, 1), SIZE)], 2, 0.9), 0.70 if abs(shift) == 4 else 1.16)
    elif label == "snag":
        # A yarn pulled out of plane, with a loop and short dragged tail.
        direction = -1 if rng.random() < 0.5 else 1
        pts = [(cx - 33, cy + 3), (cx - 10, cy + 2), (cx + 4, cy - direction * 13),
               (cx + 17, cy - direction * 17), (cx + 22, cy - direction * 4),
               (cx + 9, cy + direction * 5), (cx + 36, cy + direction * 7)]
        a = multiply(a, stroke(pts, 2, 0.7), rng.uniform(0.42, 0.67))
        a = multiply(a, stroke([(cx + 2, cy + 3), (cx + 16, cy + direction * 5)], 1), 1.12)
    elif label == "neps":
        for _ in range(int(rng.integers(5, 12))):
            x, y = cx + rng.normal(0, 23), cy + rng.normal(0, 20)
            r = rng.uniform(1.3, 4)
            a = multiply(a, ellipse((x-r, y-r, x+r, y+r), 0.5), rng.uniform(0.45, 0.77))
            if rng.random() < 0.5:
                a = multiply(a, stroke([(x-r*2, y), (x+r*2, y+r)], 1, 0.3), 0.72)
    elif label == "float":
        vertical = bool(rng.integers(2))
        if vertical:
            pts = [(cx, cy-43), (cx+2, cy-25), (cx+3, cy+19), (cx, cy+42)]
            highlight = [(cx-2, cy-23), (cx-2, cy+20)]
        else:
            pts = [(cx-43, cy), (cx-25, cy-2), (cx+19, cy-3), (cx+42, cy)]
            highlight = [(cx-23, cy+2), (cx+20, cy+2)]
        a = multiply(a, stroke(pts, int(rng.integers(3, 6)), 0.7), rng.uniform(0.55, 0.77))
        a = multiply(a, stroke(highlight, 1, 0.4), 1.16)
    elif label == "thin_place":
        yy, xx = np.mgrid[:SIZE, :SIZE]
        rx, ry = rng.uniform(22, 48), rng.uniform(28, 62)
        taper = np.clip(1 - ((xx-cx)/rx)**2 - ((yy-cy)/ry)**2, 0, 1)
        a = multiply(a, taper, rng.uniform(1.07, 1.17))
        for shift in (-10, 0, 10):
            a = multiply(a, stroke([(cx+shift, cy-ry*.7), (cx+shift, cy+ry*.7)], 1, 1), 1.12)
    elif label == "crease_mark":
        angle = rng.uniform(-0.75, 0.75)
        dx = math.tan(angle) * 150
        points = [(cx-dx, cy-100), (cx, cy), (cx+dx, cy+100)]
        a = multiply(a, stroke(points, int(rng.integers(3, 7)), 2), rng.uniform(0.7, 0.88))
        a = multiply(a, stroke([(x+3, y) for x, y in points], 2, 1.5), 1.12)
    return np.clip(a, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=ROOT / "data/train/defect_free")
    ap.add_argument("--output", type=Path, default=ROOT / "data/synthetic_greige_10")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--design-15", action="store_true", help="include five extra greige woven defects from the design catalog")
    args = ap.parse_args()
    if args.per_class < 1:
        ap.error("--per-class must be positive")
    sources = sorted(p for p in args.source.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("synth_"))
    if not sources:
        ap.error("no original clean source images found")
    # Never silently overwrite a previous run or mix incompatible label versions.
    if args.output.exists() and any(args.output.iterdir()):
        ap.error(f"output is not empty: {args.output}")
    rng = np.random.default_rng(args.seed)
    rows = []
    classes = CLASSES + DESIGN_ADDITIONS if args.design_15 else CLASSES
    for label in ("defect_free",) + classes:
        folder = args.output / "train" / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            source = sources[int(rng.integers(len(sources)))]
            a, crop = base_image(source, rng)
            if label != "defect_free":
                a = defect(a, label, rng)
            im = Image.fromarray((a * 255).astype(np.uint8), "RGB")
            if rng.random() < 0.25:
                im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 0.7))))
            name = f"greige_{i:05d}.jpg"
            im.save(folder / name, quality=int(rng.integers(88, 97)), subsampling=0)
            rows.append((f"train/{label}/{name}", label, str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source), *crop, args.seed))
        print(f"{label}: {args.per_class}", flush=True)
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("path", "label", "source", "crop_x", "crop_y", "crop_side", "seed"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} images to {args.output}")


if __name__ == "__main__":
    main()
