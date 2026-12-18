"""Create 300 isolated synthetic images shared by MobileNet and YOLO.

Fifty images per class: five defect types and clean fabric. Validation and
test sets are untouched. YOLO labels use the pixel difference before camera
effects; both models see the same final JPEG bytes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "yolo"))
import synth_defects as sd
from build_dataset import NAMES, boxes_from_change

CLASSES = ["defect_free", *NAMES]
OUT = ROOT / "experiments" / "plus300"


def main() -> None:
    files = sd.load_sources([ROOT / "data" / "train" / "defect_free"])
    rng = np.random.default_rng(300)
    records = []
    for cls in CLASSES:
        for i in range(50):
            for attempt in range(100):
                sd.SIZE = int(rng.choice([256, 384, 512]))
                before = sd.surface(rng, sd.random_base(rng, files))
                after = before if cls == "defect_free" else sd.DRAW[cls](rng, before.copy())
                boxes = [] if cls == "defect_free" else boxes_from_change(before, after, cls == "stain")
                if cls == "defect_free" or boxes:
                    break
            else:
                raise RuntimeError(f"could not generate visible {cls} defect")
            name = f"shared_{cls}_{i:03d}"
            yolo_img = OUT / "yolo" / "images" / "train" / f"{name}.jpg"
            yolo_lbl = OUT / "yolo" / "labels" / "train" / f"{name}.txt"
            mobile_img = OUT / "mobilenet" / "train" / cls / f"{name}.jpg"
            for p in (yolo_img, yolo_lbl, mobile_img):
                p.parent.mkdir(parents=True, exist_ok=True)
            sd.finish(rng, after).save(yolo_img, quality=90)
            mobile_img.write_bytes(yolo_img.read_bytes())
            c = NAMES.index(cls) if cls != "defect_free" else None
            yolo_lbl.write_text("\n".join(
                f"{c} {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}"
                for x0, y0, x1, y1 in boxes
            ))
            records.append({"name": name, "class": cls, "boxes": len(boxes)})
        print(f"{cls}: 50", flush=True)
    base = Path("D:/fabric_data/yolo/ds")
    original = sorted((base / "images" / "train").glob("*.jpg"))
    additions = sorted((OUT / "yolo" / "images" / "train").glob("*.jpg"))
    (OUT / "yolo" / "train.txt").write_text("\n".join(p.resolve().as_posix() for p in [*original, *additions]))
    (OUT / "yolo" / "data.yaml").write_text(
        f"path: {base.resolve().as_posix()}\n"
        f"train: {(OUT / 'yolo' / 'train.txt').resolve().as_posix()}\n"
        "val: images/val\ntest: images/test\n"
        "names:\n" + "\n".join(f"  {i}: {name}" for i, name in enumerate(NAMES)) + "\n"
    )
    (OUT / "manifest.json").write_text(json.dumps(records, indent=2))
    print(f"wrote {len(records)} shared images; {len(original)} original YOLO train images", flush=True)


if __name__ == "__main__":
    main()
