"""Draw synthetic defects onto clean fabric crops, for training only.

Every class gets the same mix of clean backgrounds (grey greige, light
greige, white and dyed cloth), so the model has to look at the defect itself
and cannot use cloth colour as a shortcut. Clean copies of the same
backgrounds go into defect_free for the same reason.

Images go into <data>/train/<class>/synth_*.jpg only. val/ and test/ are
never touched, so scores stay measured on real photos.

    python tools/synth_defects.py --clean D:/fabric_data/train/defect_free D:/fabric_data/afid_clean --per-class 1500
    python tools/synth_defects.py --remove          # delete every synth_* file again
    python tools/synth_defects.py --preview preview.png --clean ...   # sample sheet, writes nothing else
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["defect_free", "hole", "horizontal", "lines", "stain", "verticle"]
SIZE = 256
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------- helpers ----------

def blur(a: np.ndarray, r: float) -> np.ndarray:
    """Gaussian blur of a float [0,1] 2-D array via PIL (no scipy needed)."""
    if r <= 0:
        return a
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255


def lum(img: np.ndarray) -> np.ndarray:
    return img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def smooth_noise(rng: np.random.Generator, h: int, w: int, scale: float) -> np.ndarray:
    n = rng.random((max(2, int(h / scale)), max(2, int(w / scale)))).astype(np.float32)
    im = Image.fromarray((n * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32) / 255
    return (a - a.min()) / max(a.max() - a.min(), 1e-6)


# ---------- clean backgrounds ----------

def load_sources(dirs: list[Path]) -> list[Path]:
    files = [p for d in dirs for p in sorted(d.rglob("*")) if p.suffix.lower() in EXTS]
    files = [p for p in files if not p.name.startswith("synth_")]
    if not files:
        raise SystemExit("no clean images found in --clean folders")
    return files


def random_base(rng: np.random.Generator, files: list[Path]) -> np.ndarray:
    im = Image.open(files[rng.integers(len(files))]).convert("RGB")
    w, h = im.size
    side = int(min(w, h, rng.uniform(140, 448)))
    x, y = rng.integers(0, w - side + 1), rng.integers(0, h - side + 1)
    im = im.crop((x, y, x + side, y + side)).resize((SIZE, SIZE), Image.BILINEAR)
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    a = np.asarray(im, dtype=np.float32) / 255

    # Recolour: keep the weave texture, change the cloth shade.
    r = rng.random()
    if r < 0.30:
        return a                                   # as photographed
    L = lum(a)
    L = L - L.mean()
    L = L / max(L.std(), 1e-3) * rng.uniform(0.03, 0.09)  # weave contrast, same for every source
    if r < 0.52:   # greige / off-white / beige
        base = rng.uniform(0.55, 0.92)
        tint = np.array([1.0, rng.uniform(0.93, 1.0), rng.uniform(0.80, 0.97)], dtype=np.float32)
    elif r < 0.82:  # white / bleached
        base = rng.uniform(0.75, 0.95)
        tint = np.ones(3, dtype=np.float32)
    else:           # dyed cloth
        base = rng.uniform(0.25, 0.75)
        tint = rng.uniform(0.3, 1.0, 3).astype(np.float32)
        tint /= tint.max()
    out = (base + L)[..., None] * tint
    # Uneven lighting, as from a phone camera.
    g = smooth_noise(rng, SIZE, SIZE, 128)
    out *= (1 + (g - 0.5) * rng.uniform(0, 0.25))[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


def height_map(rng, h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    H = np.zeros((h, w), np.float32)
    kind = rng.integers(5)
    if kind == 0:   # flowers / sunbursts
        for _ in range(rng.integers(1, 5)):
            cx, cy = rng.uniform(-0.2, 1.2) * w, rng.uniform(-0.2, 1.2) * h
            r1, r2 = rng.uniform(5, 30), rng.uniform(50, 160)
            k = int(rng.integers(6, 24))
            r = np.hypot(xx - cx, yy - cy)
            th = np.arctan2(yy - cy, xx - cx)
            petal = np.clip(np.cos(k * th / 2) ** 2, 0, 1) ** rng.uniform(2, 8)
            win = np.clip((r - r1) / 6, 0, 1) * np.clip((r2 - r) / 15, 0, 1)
            H = np.maximum(H, petal * win)
            H = np.maximum(H, np.clip(1 - r / max(r1, 1), 0, 1))
    elif kind == 1:  # dot / bump grid
        p = rng.uniform(14, 60)
        ang = rng.uniform(0, math.pi)
        u = xx * math.cos(ang) + yy * math.sin(ang)
        v = -xx * math.sin(ang) + yy * math.cos(ang)
        d = np.hypot((u % p) - p / 2, (v % p) - p / 2)
        H = np.clip(1 - d / (p * rng.uniform(0.2, 0.45)), 0, 1)
    elif kind == 2:  # quilting / diamond grid
        p = rng.uniform(25, 90)
        a = np.abs(((xx + yy) % p) - p / 2) / (p / 2)
        b = np.abs(((xx - yy) % p) - p / 2) / (p / 2)
        H = np.minimum(a, b)
    elif kind == 3:  # raised blobs
        H = (smooth_noise(rng, h, w, rng.uniform(15, 50)) > rng.uniform(0.5, 0.7)).astype(np.float32)
    else:            # wide ribs (wider than a line defect)
        p = rng.uniform(18, 60)
        ang = rng.uniform(0, math.pi)
        u = xx * math.cos(ang) + yy * math.sin(ang)
        H = 0.5 + 0.5 * np.sin(u / p * 2 * math.pi)
    return blur(H, rng.uniform(1, 4))


def surface(rng, img):
    """Patterned, embossed, shiny or warm-lit cloth, applied to every class alike."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        H = height_map(rng, h, w)
        if rng.random() < 0.65:   # embossed relief
            gy, gx = np.gradient(H)
            a = rng.uniform(0, 2 * math.pi)
            shade = (gx * math.cos(a) + gy * math.sin(a)) * rng.uniform(4, 14)
            img = np.clip(img * (1 + np.clip(shade, -0.5, 0.5))[..., None], 0, 1)
            img = np.clip(img * (1 + H * rng.uniform(0.0, 0.12))[..., None], 0, 1)
        else:                     # printed pattern
            col = rng.uniform(0.4, 1.1, 3).astype(np.float32)
            m = (H * rng.uniform(0.15, 0.6))[..., None]
            img = np.clip(img * (1 - m) + img * col * m, 0, 1)
    if rng.random() < 0.3:        # colour cast
        cast = np.array([1.0, rng.uniform(0.9, 1.0), rng.uniform(0.75, 0.95)], dtype=np.float32)
        if rng.random() < 0.3:
            cast = cast[::-1].copy()
        img = np.clip(img * cast, 0, 1)
    if rng.random() < 0.35:       # glare
        g = np.zeros((h, w), np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(rng.integers(1, 4)):
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            rx, ry = rng.uniform(20, 140), rng.uniform(20, 140)
            g = np.maximum(g, np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)))
        g *= 0.6 + 0.4 * smooth_noise(rng, h, w, rng.uniform(6, 30))
        s = rng.uniform(0.25, 0.8)
        img = img + (1 - img) * (g * s)[..., None]
    if rng.random() < 0.25:       # vignette / hand shadow
        v = smooth_noise(rng, h, w, 160)
        img = img * (1 - (1 - v) * rng.uniform(0.1, 0.35))[..., None]
    return np.clip(img, 0, 1).astype(np.float32)


# ---------- defects ----------

def apply_mask(img, mask, factor):
    """Multiply luminance by `factor` where mask is on (keeps texture)."""
    f = 1 + (factor - 1) * mask
    return np.clip(img * f[..., None], 0, 1)


def hole(rng, img):
    h, w = img.shape[:2]
    r0 = rng.uniform(5, 42)
    # Keep defects central so train.py's random crop (scale >= 0.6) can't cut them off.
    cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
    n = 28
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False)
    radii = r0 * (1 + rng.normal(0, 0.3, n)).clip(0.35, 1.8)
    radii = np.convolve(np.r_[radii[-1:], radii, radii[:1]], [0.25, 0.5, 0.25], "valid")
    sx, sy = rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.4)
    pts = [(cx + sx * rr * math.cos(a), cy + sy * rr * math.sin(a)) for rr, a in zip(radii, angles)]
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    mask = np.asarray(m, dtype=np.float32) / 255

    # Shadow / pulled yarn around the rim.
    ring = blur(mask, max(2, r0 * 0.35)) - mask
    img = apply_mask(img, np.clip(ring * 2, 0, 1), rng.uniform(0.6, 0.9))

    # What shows through: dark table, bright back-light, or another colour.
    k = rng.random()
    if k < 0.6:
        fill = np.full(3, rng.uniform(0.02, 0.2), dtype=np.float32)
    elif k < 0.85:
        fill = np.full(3, rng.uniform(0.85, 1.0), dtype=np.float32)
    else:
        fill = rng.uniform(0, 1, 3).astype(np.float32)
    inner = fill * (0.9 + 0.2 * smooth_noise(rng, h, w, 6))[..., None]
    soft = blur(mask, 0.8)[..., None]
    img = img * (1 - soft) + inner * soft

    # Frayed thread ends crossing the opening along warp and weft.
    d = ImageDraw.Draw(m2 := Image.new("L", (w, h), 0))
    for _ in range(rng.integers(3, 14)):
        a = angles[rng.integers(n)]
        px, py = cx + sx * r0 * math.cos(a), cy + sy * r0 * math.sin(a)
        ln = rng.uniform(0.3, 0.9) * r0
        if rng.random() < 0.5:
            d.line([(px, py), (px - math.copysign(ln, math.cos(a)), py + rng.normal(0, 1.5))], fill=255, width=1)
        else:
            d.line([(px, py), (px + rng.normal(0, 1.5), py - math.copysign(ln, math.sin(a)))], fill=255, width=1)
    thr = np.asarray(m2, dtype=np.float32)[..., None] / 255
    yarn = np.median(img.reshape(-1, 3), 0) * rng.uniform(0.9, 1.15)
    return np.clip(img * (1 - thr) + yarn * thr, 0, 1)


def stain(rng, img):
    h, w = img.shape[:2]
    out = img
    for _ in range(1 if rng.random() < 0.7 else rng.integers(2, 5)):
        rx, ry = rng.uniform(10, 70), rng.uniform(10, 70)
        cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ell = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        field = 1 - ell + (smooth_noise(rng, h, w, rng.uniform(8, 30)) - 0.5) * 0.9
        mask = blur((field > 0).astype(np.float32), rng.uniform(1.5, 6))
        kind = rng.random()
        if kind < 0.4:     # oil / grease: darker, slightly yellow-brown
            col = np.array([0.80, 0.74, 0.60], dtype=np.float32) * rng.uniform(0.6, 0.95)
        elif kind < 0.65:  # rust / tea
            col = np.array([0.95, 0.72, 0.45], dtype=np.float32) * rng.uniform(0.75, 1.0)
        elif kind < 0.85:  # dirt / ink: grey-dark
            col = np.full(3, rng.uniform(0.35, 0.8), dtype=np.float32)
        else:              # coloured dye spot
            col = rng.uniform(0.4, 1.0, 3).astype(np.float32)
        strength = rng.uniform(0.35, 1.0)
        m = (mask * strength)[..., None]
        out = out * (1 - m) + out * col * m
        if rng.random() < 0.4:  # darker tide line at the edge
            edge = np.clip(blur(mask, 1.5) - blur(mask, 4), 0, 1) * 3
            out = apply_mask(out, np.clip(edge, 0, 1), rng.uniform(0.7, 0.9))
    return np.clip(out, 0, 1)


def band(rng, img, horizontal: bool, thick=(1, 10), coverage=(0.4, 1.0)):
    a = img if horizontal else img.transpose(1, 0, 2)
    h, w = a.shape[:2]
    y0 = rng.uniform(0.25, 0.75) * h
    t = rng.uniform(*thick)
    span = rng.uniform(*coverage) if rng.random() < 0.35 else 1.0
    x0 = rng.uniform(0.1, 0.9 - span) * w if span < 0.8 else rng.uniform(0, 1 - span) * w
    xs = np.arange(w, dtype=np.float32)
    wave = rng.uniform(0, 2.5) * np.sin(xs / rng.uniform(25, 120) + rng.uniform(0, 6))
    yy = np.arange(h, dtype=np.float32)[:, None]
    dist = np.abs(yy - (y0 + wave)[None, :])
    prof = np.clip(1 - (dist - t / 2) / 1.2, 0, 1)
    ends = ((xs >= x0) & (xs <= x0 + span * w)).astype(np.float32)
    prof *= blur(ends[None, :].repeat(3, 0), 3)[1][None, :]
    prof *= (0.55 + 0.45 * smooth_noise(rng, 1, w, rng.uniform(4, 20)))  # yarn is never perfectly even
    factor = rng.uniform(0.45, 0.85) if rng.random() < 0.6 else rng.uniform(1.15, 1.6)
    out = apply_mask(a, prof, factor)
    if rng.random() < 0.3:  # broken pick / end: yarn missing, the gap looks smeared
        sm = np.stack([blur(out[..., c], 2) for c in range(3)], -1)
        out = out * (1 - prof[..., None]) + sm * prof[..., None]
    return out if horizontal else out.transpose(1, 0, 2)


def horizontal(rng, img):
    out = band(rng, img, True)
    if rng.random() < 0.25:  # double pick
        out = band(rng, out, True)
    return out


def verticle(rng, img):
    out = band(rng, img, False, thick=(1, 6))
    if rng.random() < 0.2:
        out = band(rng, out, False, thick=(1, 4))
    return out


def lines(rng, img):
    """Several faint thin streaks, any angle (reed marks, crease lines)."""
    h, w = img.shape[:2]
    ang = rng.uniform(0, math.pi)
    k = rng.integers(2, 7)
    gap = rng.uniform(6, 30)
    off = rng.uniform(-0.15, 0.15) * w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx - w / 2) * -math.sin(ang) + (yy - h / 2) * math.cos(ang) - off
    mask = np.zeros((h, w), np.float32)
    for i in range(k):
        c = (i - (k - 1) / 2) * gap * rng.uniform(0.8, 1.2)
        mask = np.maximum(mask, np.clip(1 - np.abs(proj - c) / rng.uniform(0.6, 1.8), 0, 1))
    mask *= 0.5 + 0.5 * smooth_noise(rng, h, w, 40)
    factor = rng.uniform(0.5, 0.78) if rng.random() < 0.6 else rng.uniform(1.2, 1.5)
    return apply_mask(img, mask, factor)


DRAW = {"hole": hole, "stain": stain, "horizontal": horizontal, "lines": lines, "verticle": verticle,
        "defect_free": lambda rng, img: img}


def finish(rng, img) -> Image.Image:
    """Camera look: slight blur, noise and JPEG, applied to every class alike."""
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.4:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    a = np.asarray(im, dtype=np.float32)
    a += rng.normal(0, rng.uniform(0, 4), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def make(rng, files, cls):
    return finish(rng, DRAW[cls](rng, surface(rng, random_base(rng, files))))


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", nargs="+", type=Path, help="folders of defect-free photos")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--classes", nargs="+", default=CLASSES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--remove", action="store_true", help="delete all synth_* training images")
    ap.add_argument("--preview", type=Path, help="write a sample sheet here and stop")
    args = ap.parse_args()

    if args.remove:
        gone = [p for p in (args.data / "train").glob("*/synth_*.jpg")]
        for p in gone:
            p.unlink()
        print(f"removed {len(gone)} synthetic images")
        return

    files = load_sources(args.clean)
    rng = np.random.default_rng(args.seed)
    print(f"{len(files)} clean source images")

    if args.preview:
        cols, cell = 8, 160
        sheet = Image.new("RGB", (110 + cols * cell, len(args.classes) * cell), "white")
        d = ImageDraw.Draw(sheet)
        for r, c in enumerate(args.classes):
            d.text((4, r * cell + cell // 2 - 6), c, fill="black")
            for i in range(cols):
                sheet.paste(make(rng, files, c).resize((cell - 4, cell - 4)), (110 + i * cell, r * cell))
        sheet.save(args.preview)
        print(f"preview written to {args.preview}")
        return

    for c in args.classes:
        out = args.data / "train" / c
        out.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            make(rng, files, c).save(out / f"synth_{i:06d}.jpg", quality=int(rng.integers(80, 96)))
        print(f"{c:12s} +{args.per_class}")


if __name__ == "__main__":
    main()
