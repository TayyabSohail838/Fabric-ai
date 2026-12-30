"""Collect real garment and mixed-fabric test examples, excluding known overlaps."""
import csv
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

root = Path(__file__).resolve().parents[1]
out = root / "data/fabric_check"
out.mkdir(parents=True, exist_ok=True)
seen = set()
items = []
excluded = Counter()


def register(raw):
    with Image.open(BytesIO(raw)) as im:
        key = im.size, hashlib.sha256(im.convert("RGB").tobytes()).digest()
    if key in seen:
        return False
    seen.add(key)
    return True


with (root / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
groups = set()
for row in rows:
    path = root / "data" / row["split"] / row["file"]
    if row["split"] in ("train", "val") and path.is_file():
        groups.add(row["group"])
        register(path.read_bytes())

# Islam et al., Fabric Defect v1. Only photos with hole annotations went
# into the prior multi-hole experiment. Exclude names used for training/tuning.
previous = json.loads((root / "experiments/multi_holes/manifest.json").read_text())
used = {r["source"] for r in previous if r["split"] != "test"}
with ZipFile(root / "tmp/garments.zip") as z:
    coco = json.loads(z.read("test/_annotations.coco.json"))
    labels = {r["id"]: r["name"] for r in coco["categories"]}
    for item in coco["images"]:
        name = item["file_name"]
        group = name.lower().split(".rf.")[0]
        raw = z.read("test/" + name)
        if group in used or not register(raw):
            excluded["garment"] += 1
            continue
        used.add(group)
        annotations = [a for a in coco["annotations"] if a["image_id"] == item["id"]]
        holes = []
        for a in annotations:
            if labels[a["category_id"]] == "Hole":
                x, y, w, h = a["bbox"]
                holes.append([x/item["width"], y/item["height"],
                              (x+w)/item["width"], (y+h)/item["height"]])
        target = out / f'garment-{item["id"]}.jpg'
        target.write_bytes(raw)
        items.append(dict(image=target.relative_to(root).as_posix(), source="garment",
                          group=group, labels=sorted({labels[a["category_id"]] for a in annotations}),
                          holes=holes))

for row in rows:
    if row["split"] != "test" or row["class"] == "broken_end":
        continue
    path = root / "data/test" / row["file"]
    if not path.is_file() or row["group"] in groups or not register(path.read_bytes()):
        excluded["archive"] += 1
        continue
    items.append(dict(image=path.relative_to(root).as_posix(), source="archive",
                      group=row["group"], labels=[row["class"]]))
(out / "manifest.json").write_text(json.dumps(items, indent=2))
print(len(items), Counter((r["source"], tuple(r["labels"])) for r in items), excluded)
