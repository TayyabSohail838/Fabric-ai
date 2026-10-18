"""Find training crops that are not photos of cloth.

Some source sets ship their black-and-white label masks or thresholded
images next to the photos, and a few of those ended up as class crops. They
teach the model "black picture = defect". This lists them and, with --move,
moves them to <data>/_quarantine/<split>/<class>/ (nothing is deleted).

    python tools/find_bad_crops.py              # report only
    python tools/find_bad_crops.py --move
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def is_mask_like(p: Path) -> bool:
    g = np.asarray(Image.open(p).convert("L").resize((128, 128)), dtype=np.int16)
    # Thresholded images and label masks are almost all pure black or white.
    return float(np.mean((g < 25) | (g > 230))) > 0.75


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--move", action="store_true")
    args = ap.parse_args()
    found = Counter()
    for split in ("train", "val", "test"):
        for p in sorted((args.data / split).glob("*/*.jpg")):
            if p.name.startswith("synth_") or not is_mask_like(p):
                continue
            found[(split, p.parent.name)] += 1
            print(p.relative_to(args.data))
            if args.move:
                dst = args.data / "_quarantine" / split / p.parent.name / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), dst)
    print("\nmask-like crops per split/class:")
    for (s, c), n in sorted(found.items()):
        print(f"  {s:5s} {c:12s} {n}")
    print("moved to _quarantine" if args.move else "report only; rerun with --move to quarantine")


if __name__ == "__main__":
    main()
