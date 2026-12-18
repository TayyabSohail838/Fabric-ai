"""List available real defect labels in the project's source archives."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for name in (
    "DataSet AITEX.v1i.coco.zip",
    "Fabric Defect Detection.v1i.coco.zip",
    "Fabric-Defects.v1i.coco-segmentation.zip",
    "Fabric Defects Dataset.zip",
):
    print("\n", name, flush=True)
    with zipfile.ZipFile(ROOT / name) as archive:
        annotations = [item for item in archive.infolist() if item.filename.endswith("_annotations.coco.json")]
        if annotations:
            for item in annotations:
                data = json.loads(archive.read(item))
                labels = {entry["id"]: entry["name"] for entry in data["categories"]}
                counts = Counter(labels[entry["category_id"]] for entry in data["annotations"])
                print(item.filename, len(data["images"]), "images", dict(counts), flush=True)
                if name == "Fabric-Defects.v1i.coco-segmentation.zip":
                    by_id = {image["id"]: image["file_name"] for image in data["images"]}
                    samples = {}
                    for entry in data["annotations"]:
                        label = labels[entry["category_id"]]
                        if label not in samples:
                            samples[label] = by_id[entry["image_id"]]
                    print("sample names", samples, flush=True)
        else:
            groups = Counter(item.filename.split("/")[2] for item in archive.infolist()
                             if not item.is_dir() and len(item.filename.split("/")) >= 4)
            print("class folders", dict(groups), flush=True)
