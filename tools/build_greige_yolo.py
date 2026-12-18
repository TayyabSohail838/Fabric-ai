"""Build an isolated 13-class experimental YOLO dataset.

The original five-class YOLO dataset and model are never changed. Synthetic
boxes come from the pixels changed by the defect generator. Exact-match COCO
boxes are included where public real photos exist.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import build_dataset as base_data  # noqa: E402
import synth_greige_10 as greige  # noqa: E402
import yolo.build_dataset as yolo_data  # noqa: E402
from extract_greige_real_extra import source_group  # noqa: E402

NAMES = [
    "broken_end", "broken_pick", "slub", "knot", "oil_stain",
    "double_weft", "foreign_fibre", "reed_mark", "snag", "neps",
    "float", "thin_place", "crease_mark",
]
ARCHIVES = [
    ("DataSet AITEX.v1i.coco.zip", "aitex", {
        "002-Broken-End": "broken_end", "010-Broken-Pick": "broken_pick", "030-Nep": "neps",
    }),
    ("Fabric-Defects.v1i.coco-segmentation.zip", "seg", {
        "Oil stain": "oil_stain", "knots": "knot", "crease": "crease_mark",
    }),
]
PRIORITY = {"train": 0, "val": 1, "test": 2}


def keep_segment(label: str, filename: str) -> bool:
    import re

    if label == "oil_stain":
        return bool(re.match(r"^c\d+r\d+e\d+n\d+", filename))
    if label == "knot":
        return filename.startswith("Knots_") or bool(re.match(r"^\d{4}_027_", filename))
    if label == "crease_mark":
        return bool(re.match(r"^\d{4}_023_", filename))
    return True


def assigned_splits() -> dict[str, str]:
    result = {}
    with (ROOT / "data/manifest.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            result[row["group"]] = row["split"]
    with (ROOT / "data/greige_real_extra/manifest.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            result.setdefault(row["group"], row["assigned_split"])
    return result


def add_real(out: Path, counts: Counter) -> None:
    fixed = assigned_splits()
    records = []
    for archive_name, source, labels in ARCHIVES:
        with zipfile.ZipFile(ROOT / archive_name) as archive:
            for annotation_file in sorted(n for n in archive.namelist() if n.endswith("_annotations.coco.json")):
                source_split = annotation_file.split("/")[0].replace("valid", "val")
                data = json.loads(archive.read(annotation_file))
                categories = {c["id"]: c["name"] for c in data["categories"]}
                by_image = defaultdict(list)
                for annotation in data["annotations"]:
                    label = labels.get(categories[annotation["category_id"]])
                    if label:
                        by_image[annotation["image_id"]].append((label, annotation["bbox"]))
                folder = annotation_file.rsplit("/", 1)[0]
                for image in data["images"]:
                    filename = image["file_name"]
                    boxes = [(label, box) for label, box in by_image[image["id"]]
                             if source != "seg" or keep_segment(label, filename)]
                    if not boxes:
                        continue
                    group = base_data.source_key(source, filename)
                    extra_group = source_group(source, filename)
                    records.append((archive_name, f"{folder}/{filename}", source_split,
                                    group, extra_group, boxes))

    # Every augmented copy of one source photo belongs to one split.
    inferred = {}
    for _, _, source_split, group, extra_group, _ in records:
        if group in fixed or extra_group in fixed:
            continue
        current = inferred.get(group)
        if current is None or PRIORITY[source_split] > PRIORITY[current]:
            inferred[group] = source_split

    archives = {name: zipfile.ZipFile(ROOT / name) for name, _, _ in ARCHIVES}
    try:
        for index, (archive_name, path, _, group, extra_group, annotations) in enumerate(records):
            split = fixed.get(group) or fixed.get(extra_group) or inferred[group]
            with Image.open(io.BytesIO(archives[archive_name].read(path))) as original:
                image = original.convert("RGB")
            if yolo_data.mask_like(image):
                continue
            width, height = image.size
            boxes = []
            for label, (x, y, w, h) in annotations:
                if w <= 0 or h <= 0 or w * h / (width * height) > 0.85:
                    continue
                x0, y0 = max(0, x) / width, max(0, y) / height
                x1, y1 = min(width, x + w) / width, min(height, y + h) / height
                if x1 > x0 and y1 > y0:
                    boxes.append((NAMES.index(label), x0, y0, x1, y1))
                    counts[split, "real", label] += 1
            if boxes:
                image.thumbnail((640, 640), Image.Resampling.BILINEAR)
                yolo_data.save(out, split, f"real_{index:05d}", image, boxes)
    finally:
        for archive in archives.values():
            archive.close()


def add_synthetic(out: Path, count: int, rng: np.random.Generator, counts: Counter) -> None:
    sources = sorted(p for p in (ROOT / "data/train/defect_free").glob("*.jpg")
                     if not p.name.startswith("synth_"))
    if len(sources) < 30:
        raise ValueError("Need at least 30 distinct clean source photos")
    rng.shuffle(sources)
    n_train = int(len(sources) * 0.8)
    n_val = int(len(sources) * 0.1)
    pools = {"train": sources[:n_train], "val": sources[n_train:n_train + n_val],
             "test": sources[n_train + n_val:]}
    greige.SIZE = 256
    for split, pool in pools.items():
        n = count if split == "train" else max(8, count // 5)
        for label in NAMES + ["clean"]:
            for index in range(n):
                source = pool[int(rng.integers(len(pool)))]
                before, _ = greige.base_image(source, rng)
                after = before if label == "clean" else greige.defect(before.copy(), label, rng)
                image = Image.fromarray((after * 255).astype(np.uint8), "RGB")
                boxes = []
                if label != "clean":
                    changes = yolo_data.boxes_from_change(before, after, label in ("neps", "oil_stain"))
                    if not changes:
                        continue
                    boxes = [(NAMES.index(label), *box) for box in changes]
                    counts[split, "synthetic", label] += len(boxes)
                yolo_data.save(out, split, f"synth_{label}_{index:04d}", image, boxes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/greige_yolo_13/ds")
    parser.add_argument("--per-class", type=int, default=80)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output must be empty; this script never deletes a dataset")
    if args.per_class < 8:
        parser.error("--per-class must be at least 8")
    counts = Counter()
    add_real(args.out, counts)
    add_synthetic(args.out, args.per_class, np.random.default_rng(20261217), counts)
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(NAMES))
    root = args.out.resolve().as_posix()
    (args.out / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    for split in ("val", "test"):
        paths = sorted((args.out / "images" / split).glob("real_*.jpg"))
        (args.out / f"{split}_real.txt").write_text("\n".join(p.resolve().as_posix() for p in paths))
        (args.out / f"{split}_real.yaml").write_text(
            f"path: {root}\ntrain: images/train\nval: {split}_real.txt\nnames:\n{names}\n")
    print("Dataset:", args.out)
    for name in NAMES:
        print(name, *(counts[split, kind, name] for split in ("train", "val", "test")
                      for kind in ("real", "synthetic")))


if __name__ == "__main__":
    main()
