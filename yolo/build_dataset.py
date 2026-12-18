"""Build the YOLO detection dataset (images + boxes) for live defect detection.

Sources:
  * real photos with usable boxes: Fabric Defect Detection and the TILDA images
    in Fabric-Defects. Label masks, loose boxes and the fragmented Hole_* images
    are left out.
  * synthetic defects from tools/synth_defects.py. Each box comes from the
    difference between the clean and the defect image, so it is exact.
  * clean cloth with no boxes, which teaches the model when to stay silent.

Real photos keep the train/val/test split in data/manifest.csv. Synthetic
images use clean photos from their own split only. AFID's separate folder isn't
used, because copies of its photos can also be in the val and test sets.

    python yolo/build_dataset.py --out D:/fabric_data/yolo/ds
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_dataset as bd  # noqa: E402
import synth_defects as sd  # noqa: E402

NAMES = ["hole", "horizontal", "lines", "stain", "verticle"]
FULL = 0.85   # boxes this big are "whole image" labels, not locations
LOOSE = 0.35  # photos with a box between LOOSE and FULL are skipped
SAVE = 640    # longest side of saved real photos


def mask_like(img: Image.Image) -> bool:
    a = np.asarray(img.resize((256, 256), Image.NEAREST).convert("L"))
    return float(((a < 12) | (a > 243)).mean()) > 0.9 or binary_like(img)


def binary_like(img: Image.Image) -> bool:
    """Noisy masks: colourless, with strong black and white and little between."""
    a = np.asarray(img.resize((256, 256), Image.NEAREST), dtype=np.int16)
    grey = float((a.max(2) - a.min(2)).mean()) < 4
    g = a.mean(2)
    return grey and float(((g < 40) | (g > 215)).mean()) > 0.8 and float((g > 215).mean()) > 0.002


def save(out: Path, split: str, name: str, img: Image.Image, boxes: list) -> None:
    """boxes: (class index, x0, y0, x1, y1) as fractions of the image."""
    for kind in ("images", "labels"):
        (out / kind / split).mkdir(parents=True, exist_ok=True)
    img.save(out / "images" / split / f"{name}.jpg", quality=90)
    rows = [f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
            for c, x0, y0, x1, y1 in boxes]
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(rows))


# ---------- real photos ----------

def real(out: Path, zpath: Path, source: str, splits: dict, family, count, skipped) -> None:
    z = zipfile.ZipFile(zpath)
    n = 0
    for ann in sorted(p for p in z.namelist() if p.endswith("_annotations.coco.json")):
        d = json.loads(z.read(ann))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        by = defaultdict(list)
        for a in d["annotations"]:
            by[a["image_id"]].append(a)
        for im in d["images"]:
            lm = family(im["file_name"])
            if lm is None:
                continue
            keep = [(a, lm[cats[a["category_id"]]]) for a in by[im["id"]] if cats[a["category_id"]] in lm]
            if not keep:
                continue
            # Same photo id as tools/build_dataset.py, so the split matches.
            group = bd.source_key(source, im.get("extra", {}).get("name", im["file_name"]))
            if re.fullmatch(r"fdd:\d+", group):
                group += "-" + Counter(c for _, c in keep).most_common(1)[0][0]
            split = splits.get(group)
            if split is None:
                skipped["not in manifest"] += 1
                continue
            img = Image.open(io.BytesIO(z.read(f"{ann.rsplit('/', 1)[0]}/{im['file_name']}"))).convert("RGB")
            if mask_like(img):
                skipped["mask"] += 1
                continue
            W, H = img.size
            boxes, loose = [], False
            for a, cls in keep:
                x, y, w, h = a["bbox"]
                area = w * h / (W * H)
                if area > FULL:
                    continue
                loose |= area > LOOSE
                x0, y0 = max(0, x) / W, max(0, y) / H
                x1, y1 = min(W, x + w) / W, min(H, y + h) / H
                if x1 > x0 and y1 > y0:
                    boxes.append((NAMES.index(cls), x0, y0, x1, y1))
            if loose or not boxes:
                skipped["loose or whole-image boxes"] += 1
                continue
            img.thumbnail((SAVE, SAVE), Image.BILINEAR)
            save(out, split, f"real_{source}_{n:05d}", img, boxes)
            n += 1
            for b in boxes:
                count[split, "real", NAMES[b[0]]] += 1


# ---------- synthetic defects ----------

def boxes_from_change(before: np.ndarray, after: np.ndarray, several: bool) -> list:
    d = np.abs(after - before).max(2)
    if d.max() < 0.08:  # nobody could see this one
        return []
    m = d > max(0.02, 0.15 * float(d.max()))
    H, W = m.shape
    if several:  # separate stains get separate boxes
        lab, _ = ndimage.label(ndimage.binary_dilation(m, iterations=4))
        parts = [m & (lab == i + 1) for i in range(lab.max())]
    else:
        parts = [m]
    out = []
    for p in parts:
        if p.sum() < 25:
            continue
        ys, xs = np.where(p)
        x0, x1, y0, y1 = xs.min() - 2, xs.max() + 3, ys.min() - 2, ys.max() + 3
        if x1 - x0 < 10:
            c = (x0 + x1) / 2
            x0, x1 = c - 5, c + 5
        if y1 - y0 < 10:
            c = (y0 + y1) / 2
            y0, y1 = c - 5, c + 5
        out.append((max(0, x0) / W, max(0, y0) / H, min(W, x1) / W, min(H, y1) / H))
    return out


DRAW = {
    "hole": sd.hole,
    "stain": sd.stain,
    "lines": sd.lines,
    "horizontal": lambda rng, im: sd.band(rng, im, True),
    "verticle": lambda rng, im: sd.band(rng, im, False, thick=(1, 6)),
}


def synth(out: Path, split: str, files: list[Path], per_class: int, rng, count) -> None:
    for cls in NAMES + ["clean"]:
        i = 0
        while i < per_class:
            # Defects are drawn in pixels, so a bigger canvas makes them smaller in frame.
            sd.SIZE = int(rng.choice([256, 384, 512]))
            base = sd.surface(rng, sd.random_base(rng, files))
            boxes, img = [], base
            if cls != "clean":
                img = DRAW[cls](rng, base.copy())
                boxes = [(NAMES.index(cls), *b) for b in boxes_from_change(base, img, cls == "stain")]
                if not boxes:
                    continue
            save(out, split, f"synth_{cls}_{i:05d}", sd.finish(rng, img), boxes)
            i += 1
            if cls == "clean":
                count[split, "synth", "(clean images)"] += 1
            for b in boxes:
                count[split, "synth", NAMES[b[0]]] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--synth-train", type=int, default=350, help="synthetic training images per class")
    ap.add_argument("--synth-eval", type=int, default=40, help="synthetic val and test images per class")
    ap.add_argument("--clean-train", type=int, default=300, help="real clean training photos")
    args = ap.parse_args()

    for kind in ("images", "labels"):  # only ever clears this script's own output
        shutil.rmtree(args.out / kind, ignore_errors=True)
    rng = np.random.default_rng(0)
    count, skipped = Counter(), Counter()
    with open(args.data / "manifest.csv", newline="") as f:
        splits = {r["group"]: r["split"] for r in csv.DictReader(f)}

    real(args.out, bd.FDD_ZIP, "fdd", splits, lambda n: bd.FDD_MAP, count, skipped)
    tilda = bd.SEG_MAP["tilda"]
    real(args.out, bd.SEG_ZIP, "seg", splits,
         lambda n: tilda if bd.seg_family(n) == "tilda" else None, count, skipped)

    for split, n_synth, n_clean in (("train", args.synth_train, args.clean_train),
                                    ("val", args.synth_eval, 60), ("test", args.synth_eval, 83)):
        files = sd.load_sources([args.data / split / "defect_free"])
        pick = rng.permutation(len(files))[:n_clean]
        for j, k in enumerate(pick):
            img = Image.open(files[k]).convert("RGB")
            save(args.out, split, f"real_clean_{j:05d}", img, [])
            count[split, "real", "(clean images)"] += 1
        synth(args.out, split, files, n_synth, rng, count)

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    root = args.out.resolve().as_posix()
    (args.out / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    # The same images by origin, so real-photo scores can be read on their own.
    for split in ("val", "test"):
        for kind in ("real", "synth"):
            imgs = sorted((args.out / "images" / split).glob(f"{kind}_*.jpg"))
            (args.out / f"{split}_{kind}.txt").write_text("\n".join(p.resolve().as_posix() for p in imgs))
            (args.out / f"{split}_{kind}.yaml").write_text(
                f"path: {root}\ntrain: images/train\nval: {split}_{kind}.txt\nnames:\n{names}\n")

    print("skipped real images:", dict(skipped))
    print(f"\n{'boxes':16s}" + "".join(f"{s + ' ' + k:>13s}" for s in ("train", "val", "test") for k in ("real", "synth")))
    for c in NAMES + ["(clean images)"]:
        print(f"{c:16s}" + "".join(f"{count[s, k, c]:13d}" for s in ("train", "val", "test") for k in ("real", "synth")))
    for s in ("train", "val", "test"):
        print(s, "images:", len(list((args.out / "images" / s).glob("*.jpg"))))


if __name__ == "__main__":
    main()
