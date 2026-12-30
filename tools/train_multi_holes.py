"""Fine-tune YOLO with several openings per frame and matched nep controls."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from train_neps import nep
from train_pinhole import ROOT, marking, read_image
from yolo_hole_localization import RUN


OUT = ROOT / "experiments/multi_holes"
DATASET = RUN / "dataset"
GARMENTS = ROOT / "tmp/garments.zip"
# Islam et al., Fabric Defect v1, CC BY 4.0, doi:10.17632/y62b4pfyz2.1
SHA256 = "7571b4bf09c8350798c9f26822394c298d44c568d512184e90ac1e994c302523"


def garments():
    with GARMENTS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected Mendeley archive")
    seen = set()
    with ZipFile(GARMENTS) as archive:
        for split, directory in (("test", "test"), ("val", "valid"), ("train", "train")):
            annotations = json.loads(archive.read(directory + "/_annotations.coco.json"))
            holes = defaultdict(list)
            for row in annotations["annotations"]:
                if row["category_id"] == 5:
                    x, y, w, h = row["bbox"]
                    if min(w, h) >= 3:
                        holes[row["image_id"]].append([x/640, y/640, (x+w)/640, (y+h)/640])
            for item in annotations["images"]:
                name = item["file_name"]
                group = name.lower().split(".rf.")[0]
                if group in seen or item["id"] not in holes:
                    continue
                seen.add(group)
                raw = archive.read(directory + "/" + name)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                assert image.shape[:2] == (640, 640)
                yield split, group, image[:, :, ::-1], holes[item["id"]]


def render(base, count, rng, refine=False, tufts=None):
    image = np.rot90(base, int(rng.integers(4))).astype(np.float32) / 255
    image *= rng.uniform(.82, 1.12)
    boxes = []
    cells = rng.choice(36, count + 3, replace=False)
    if refine and count >= 2 and rng.random() < .45:
        # Keep the first pair within a cell, with room for both rims.
        cells[1] = cells[0]
    for i, cell in enumerate(cells):
        x, y = np.array([cell % 6, cell // 6]) * 69 + rng.integers(25, 44, 2)
        if count >= 2 and cells[1] == cells[0] and i < 2:
            x = int(cell%6)*69 + (24 if i == 0 else 44)
        tile = image[y-24:y+24, x-24:x+24]
        radius = rng.uniform(2.6, 8.5) if refine else rng.uniform(3, 14)
        if i >= count:
            tile[:] = nep(tile, 24, 24, radius * (.85 if refine else .55), rng)
            if tufts is not None:
                tufts.append((x,y,radius))
            continue
        opening = marking(tile, 24, 24, radius, "hole", rng)
        yy, xx = np.where(np.max(np.abs(opening - tile), axis=2) > .035)
        if not len(xx):
            continue
        tile[:] = opening
        boxes.append([(x-24+xx.min())/416, (y-24+yy.min())/416,
                      (x-23+xx.max())/416, (y-23+yy.max())/416])
    blurred = cv2.GaussianBlur(image, (0, 0), rng.uniform(.3, .95))
    return np.uint8(np.clip(blurred, 0, 1)*255), boxes


def build(out):
    out.mkdir(exist_ok=False, parents=True)
    records = []
    inputs = defaultdict(list)
    for split in ("train", "val", "test"):
        for folder in ("images", "labels"):
            (out / folder / split).mkdir(parents=True)

    def save(split, name, image, boxes, source):
        path = out / "images" / split / (name + ".jpg")
        if not cv2.imwrite(str(path), image[:, :, ::-1]):
            raise OSError(path)
        lines = [f"0 {(a+c)/2:.7f} {(b+d)/2:.7f} {c-a:.7f} {d-b:.7f}" for a,b,c,d in boxes]
        (out / "labels" / split / (name + ".txt")).write_text("\n".join(lines))
        inputs[split].append(path.as_posix())
        records.append(dict(image=str(path.relative_to(out)), split=split, source=source, boxes=boxes))

    for i, (split, group, image, boxes) in enumerate(garments()):
        save(split, f"garment_{i}", image, boxes, group)
    print("Unique garment images", {k: len(v) for k,v in inputs.items()}, flush=True)
    for split, n, seed in (("train", 300, 3012), ("val", 30, 3013), ("test", 60, 3014)):
        rng = np.random.default_rng(seed)
        clean = sorted((DATASET / "images" / split).glob("clean_*.jpg"))
        for i in range(n):
            path = clean[i % len(clean)]
            count = i % 6 if split == "train" else (3 if i % 3 else 0)
            image, boxes = render(read_image(path), count, rng)
            save(split, f"multi_{i}", image, boxes, path.name)
        prev = (DATASET / f"{split}.txt").read_text().splitlines()
        inputs[split].extend(p for p in prev if "synthetic_" not in p and
                             (split != "train" or "yolo_hole_localization" in p))
        (out / f"{split}.txt").write_text("\n".join(inputs[split]))
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names: [hole, horizontal, lines, stain, verticle]\n")
    (out / "manifest.json").write_text(json.dumps(records, indent=2))
    print("YOLO image counts", {k: len(v) for k,v in inputs.items()}, flush=True)


def refine_data(out):
    from collections import Counter
    rng = np.random.default_rng(4015)
    root = out / "additional"
    for folder in ("images", "labels"):
        (root / folder / "train").mkdir(parents=True, exist_ok=True)
    inputs = (out / "train.txt").read_text().splitlines()
    # Add new patches using the reviewed backgrounds and real archive weave.
    clean = sorted((DATASET / "images/train").glob("clean_*.jpg"))
    replay = ROOT / "data/yolo/ds"
    extra = sorted((replay / "images/train").glob("real_clean*.jpg"))
    rng.shuffle(extra)
    counts = Counter()
    for i in range(360):
        path = clean[i % len(clean)] if rng.random() < .65 else extra[i % len(extra)]
        image = cv2.resize(read_image(path), (416,416))
        count = [0,3,2,4,3,1][i%6]
        image, boxes = render(image, count, rng, True)
        target = root / "images/train" / f"near_{i}.jpg"
        if not cv2.imwrite(str(target),image[:,:,::-1]):
            raise OSError(target)
        lines = [f"0 {(a+c)/2:.7f} {(b+d)/2:.7f} {c-a:.7f} {d-b:.7f}" for a,b,c,d in boxes]
        (root / "labels/train" / f"near_{i}.txt").write_text("\n".join(lines))
        inputs.append(target.as_posix())
        counts[len(boxes)] += 1
    # Replay annotated training examples for the other existing YOLO classes.
    real = [path for path in sorted((replay / "images/train").glob("real*.jpg"))
            if "clean" not in path.name and (replay / "labels/train" / (path.stem + ".txt")).is_file()]
    rng.shuffle(real)
    inputs.extend(path.as_posix() for path in real[:100])
    (out / "refine.txt").write_text("\n".join(inputs))
    yaml = (out / "data.yaml").read_text().replace("train: train.txt","train: refine.txt")
    (out / "refine.yaml").write_text(yaml)
    print("Refinement images", len(inputs), counts, flush=True)


def fit(out, epochs, weights, name, refine):
    os.environ["YOLO_CONFIG_DIR"] = str(out / "config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    torch.set_num_threads(4)
    model = YOLO(weights)
    data = out / ("refine.yaml" if refine else "data.yaml")
    model.train(data=str(data), epochs=epochs, imgsz=352, batch=8, device="cpu",
                workers=0, amp=False, plots=False, freeze=16, lr0=.0015, optimizer="AdamW",
                mosaic=0, mixup=0, scale=.12, translate=.06, fliplr=.5, flipud=.5,
                seed=3012, project=str(out), name=name, warmup_epochs=.5)
    selected = YOLO(model.trainer.best)
    selected.export(format="onnx", imgsz=416, opset=17, simplify=False, dynamic=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--weights", type=Path, default=RUN / "fit/weights/best.pt")
    parser.add_argument("--name", default="fit")
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out = args.out.resolve()
    if not (args.out / "manifest.json").exists():
        build(args.out)
    if args.refine:
        refine_data(args.out)
    fit(args.out, args.epochs, args.weights, args.name, args.refine)
