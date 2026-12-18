"""Audit the IMG_7289 synthetic set and known cross-dataset source overlap."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/synthetic_img7289"


def records(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    rows = records(DATA / "manifest.csv")
    errors = []
    classes = Counter()
    digests = set()
    sources = set()
    base_minimums = []
    for row in rows:
        label = row["label"]
        classes[label] += 1
        if not row["path"].startswith(f"train/{label}/"):
            errors.append(f"bad training path: {row['path']}")
        if row["source_group"] != "IMG_7289_one_clip_train_only":
            errors.append(f"bad source group: {row['path']}")
        path = DATA / row["path"]
        source = ROOT / Path(row["source"].replace("\\", "/"))
        sources.add(str(source))
        if not path.is_file() or not source.is_file():
            errors.append(f"missing file: {row['path']}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in digests:
            errors.append(f"duplicate generated image: {row['path']}")
        digests.add(digest)
        with Image.open(path) as generated:
            generated.load()
            if generated.size != (256, 256) or generated.mode != "RGB":
                errors.append(f"wrong image shape/mode: {row['path']}")
        x, y, side = (int(row[key]) for key in ("crop_x", "crop_y", "crop_side"))
        with Image.open(source) as frame:
            if not (0 <= x <= frame.width - side and 0 <= y <= frame.height - side):
                errors.append(f"crop outside source: {row['path']}")
            source_crop = frame.convert("L").crop((x, y, x + side, y + side))
        minimum = float(np.quantile(np.asarray(source_crop), 0.01))
        base_minimums.append(minimum)
        if minimum < 65:
            errors.append(f"source patch includes dark opening: {row['path']}")
    if len(classes) != 16 or len(set(classes.values())) != 1:
        errors.append("class balance/count mismatch")
    if len(sources) > 16 or len(sources) < 8:
        errors.append("unexpected source frame count")
    base_train_groups = {row["group"] for row in records(ROOT / "data/manifest.csv")
                         if row["split"] == "train"}
    overlapping = Counter(row["assigned_split"] for row in records(ROOT / "data/greige_real_extra/manifest.csv")
                          if row["assigned_split"] in ("val", "test") and row["group"] in base_train_groups)
    result = {"status": "pass" if not errors else "fail", "images": len(rows),
              "class_counts": dict(sorted(classes.items())), "source_frames": len(sources),
              "minimum_source_patch_1pct_gray": min(base_minimums) if base_minimums else None,
              "overlapping_extra_crops_to_exclude": dict(overlapping), "errors": errors}
    (DATA / "sqa.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
