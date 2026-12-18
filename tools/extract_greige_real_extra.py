"""Extract exact-match real labels for five greige classes from source archives.

Uses native AITEX for broken_pick/neps and the segmentation archive for
oil_stain/knot/crease_mark. Groups augmented copies by source photograph.
When a photo also occurs in the base dataset, its base split takes precedence.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCES = (
    ("DataSet AITEX.v1i.coco.zip", "aitex", {
        "010-Broken-Pick": "broken_pick", "030-Nep": "neps",
    }),
    ("Fabric-Defects.v1i.coco-segmentation.zip", "seg", {
        "Oil stain": "oil_stain", "knots": "knot", "crease": "crease_mark",
    }),
)
PRIORITY = {"train": 0, "val": 1, "test": 2}


def source_group(source, filename):
    stem = re.sub(r"\.rf\.[0-9a-f]+\.jpg$", "", filename)
    stem = re.sub(r"\.(png|jpe?g|bmp)$", "", stem, flags=re.I)
    stem = re.sub(r"_(png|jpg|jpeg|bmp)$", "", stem, flags=re.I)
    stem = re.sub(r"[^0-9a-z]+", "", stem.lower())
    return source + ":" + stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data/greige_real_extra")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output must be empty to avoid mixing dataset versions")
    records = []
    archives = {}
    for zip_name, source, mapping in SOURCES:
        archive = zipfile.ZipFile(ROOT / zip_name)
        archives[source] = archive
        for annotation_path in sorted(name for name in archive.namelist() if name.endswith("_annotations.coco.json")):
            split = annotation_path.split("/")[0]
            split = "val" if split == "valid" else split
            data = json.loads(archive.read(annotation_path))
            categories = {entry["id"]: entry["name"] for entry in data["categories"]}
            images = {entry["id"]: entry for entry in data["images"]}
            folder = annotation_path.rsplit("/", 1)[0]
            for annotation in data["annotations"]:
                category = categories[annotation["category_id"]]
                if category not in mapping:
                    continue
                image = images[annotation["image_id"]]
                filename = image["file_name"]
                if source == "seg":
                    # Avoid broad categories and duplicate AITEX exports. Oil
                    # stains come from TILDA; knots/creases from named photos.
                    if category == "Oil stain" and not re.match(r"^c\d+r\d+e\d+n\d+", filename):
                        continue
                    if category == "knots" and not (filename.startswith("Knots_") or re.match(r"^\d{4}_027_", filename)):
                        continue
                    if category == "crease" and not re.match(r"^\d{4}_023_", filename):
                        continue
                records.append({"source": source, "source_split": split,
                                "label": mapping[category], "group": source_group(source, filename),
                                "archive_path": f"{folder}/{filename}", "bbox": annotation["bbox"]})
    # Keep every crop of the same photo in one split. Test takes precedence,
    # then validation, then train when the export repeated a photo.
    # Reuse the original classification split when an archive contains the
    # same source photo. Otherwise a test crop can inherit a trained backbone.
    base_splits = {}
    with (ROOT / "data/manifest.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            group = row["group"]
            split = row["split"]
            if group in base_splits and base_splits[group] != split:
                raise ValueError(f"base source group crosses splits: {group}")
            base_splits[group] = split
    group_split = {}
    for record in records:
        group = record["group"]
        if group in base_splits:
            group_split[group] = base_splits[group]
            continue
        split = record["source_split"]
        if group not in group_split or PRIORITY[split] > PRIORITY[group_split[group]]:
            group_split[group] = split
    counts = Counter()
    written = []
    for record in records:
        split, label = group_split[record["group"]], record["label"]
        archive = archives[record["source"]]
        with Image.open(io.BytesIO(archive.read(record["archive_path"]))) as original:
            image = original.convert("RGB")
        x, y, w, h = record["bbox"]
        side = max(w, h, 64) * 1.25
        cx, cy = x + w / 2, y + h / 2
        x0, y0 = max(0, round(cx - side / 2)), max(0, round(cy - side / 2))
        x1, y1 = min(image.width, round(cx + side / 2)), min(image.height, round(cy + side / 2))
        if x1 <= x0 or y1 <= y0:
            continue
        crop = image.crop((x0, y0, x1, y1))
        crop.thumbnail((448, 448), Image.Resampling.BILINEAR)
        counts[(split, label)] += 1
        filename = f"{record['source']}_{counts[(split, label)]:05d}.jpg"
        path = args.out / split / label / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(path, quality=92)
        written.append({"path": str(path.relative_to(args.out)), "label": label,
                        "group": record["group"], "source": record["source"],
                        "source_split": record["source_split"], "assigned_split": split})
    with (args.out / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "label", "group", "source", "source_split", "assigned_split"])
        writer.writeheader(); writer.writerows(written)
    for archive in archives.values():
        archive.close()
    print("total", len(written), "groups", len(group_split), flush=True)
    for key, count in sorted(counts.items()):
        print(key, count, flush=True)


if __name__ == "__main__":
    main()
