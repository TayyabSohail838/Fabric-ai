"""Create source-grouped square AFID clean crops for domain-shift checking."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=ROOT / "data/greige_afid_split")
args = parser.parse_args()
if args.out.exists() and any(args.out.iterdir()):
    parser.error("output must be empty")
files = sorted((ROOT / "data/afid_clean").glob("*.png"))
groups = sorted({path.name.split("_")[0] for path in files})
if len(groups) != 7:
    parser.error(f"expected seven AFID source groups, found {len(groups)}")
assignment = {group: ("train" if i < 5 else "val" if i == 5 else "test") for i, group in enumerate(groups)}
rows = []
for path in files:
    group = path.name.split("_")[0]
    with Image.open(path) as original:
        image = original.convert("RGB")
    w, h = image.size
    side = min(w, h)
    image = image.crop(((w-side)//2, (h-side)//2, (w+side)//2, (h+side)//2))
    target = args.out / assignment[group] / "defect_free" / (path.stem + ".jpg")
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, quality=95)
    rows.append((str(target.relative_to(args.out)), group, assignment[group]))
with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(("path", "source_group", "split"))
    writer.writerows(rows)
print(assignment)
print("crops", len(rows))
