"""Build tight hole boxes, fine-tune the existing YOLO, and score localization."""
import argparse
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "tmp/holes_drive"
RUN = ROOT / "experiments/yolo_hole_localization"
ANNOTATIONS = ROOT / "real_greige_samples/holes_2026-12-29"
ARCHIVE = ROOT / "data/yolo/ds"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def position(image, x, y, scale):
    side = round(min(image.size) * scale)
    left = max(0, min(image.width - side, round(x - side / 2)))
    top = max(0, min(image.height - side, round(y - side / 2)))
    return left, top, left + side, top + side


def relative(box, view):
    x, y, x1, y1 = view
    return [max(0, min(1, value)) for value in
            ((box[0] - x) / (x1 - x), (box[1] - y) / (y1 - y),
             (box[2] - x) / (x1 - x), (box[3] - y) / (y1 - y))]


def build(out):
    rng = random.Random(1229)
    original = read_csv(ANNOTATIONS / "annotations.csv")
    boxes = {row["id"]: row for row in read_csv(ANNOTATIONS / "yolo_review_boxes.csv")}
    partitions = {split: [r for r in original if r["split"] == split and r["label"] == "hole"]
                  for split in ("train", "val", "test")}
    partitions["test"].extend(dict(source=r["source"], x=r["hole_x"], y=r["hole_y"])
                              for r in read_csv(ANNOTATIONS / "sqa_frames.csv"))
    sources = {"train": set(), "val": set(), "test": set()}
    records, textures = [], []

    def save(split, key, image, labels, view):
        path = out / "images" / split / f"{key}.jpg"
        target = out / "labels" / split / f"{key}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, quality=94, subsampling=0)
        lines = []
        for cls, (x0, y0, x1, y1) in labels:
            lines.append(f"{cls} {(x0+x1)/2:.7f} {(y0+y1)/2:.7f} {x1-x0:.7f} {y1-y0:.7f}")
        target.write_text("\n".join(lines), encoding="utf-8")
        records.append(dict(image=str(path.relative_to(out)), split=split, view=view, boxes=labels))

    for split, rows in partitions.items():
        by_source = defaultdict(list)
        for i, row in enumerate(rows):
            key = f"{split}{i}"
            if key in boxes:
                by_source[row["source"]].append((key, row))
        for source, annotations in by_source.items():
            sources[split].add(source)
            with Image.open(RAW / (source + ".jpg")) as opened:
                image = opened.convert("RGB")
            coords = []
            for key, row in annotations:
                region = position(image, float(row["x"]) * image.width, float(row["y"]) * image.height, .12)
                left, top = region[:2]
                f = (region[2] - left) / 200
                b = boxes[key]
                coords.append((left + f * float(b["x0"]), top + f * float(b["y0"]),
                               left + f * float(b["x1"]), top + f * float(b["y1"])))
            for (key, _), b in zip(annotations, coords, strict=True):
                cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
                scales = (.16, .23, .34, .49, .68, .84) if split == "train" else (.23, .50)
                for j, scale in enumerate(scales):
                    shift = min(image.size) * scale * .20 if split == "train" else 0
                    view = position(image, cx + rng.uniform(-shift, shift), cy + rng.uniform(-shift, shift), scale)
                    labels = [(0, relative(item, view)) for item in coords if intersection(item, view) > .45 * area(item)]
                    if labels:
                        save(split, f"{key}_{j}", image.crop(view).resize((416, 416), Image.Resampling.LANCZOS),
                             labels, "detail" if j == 0 else "wide")
            if split != "train":
                frame = image.copy()
                frame.thumbnail((1280, 1280))
                save(split, source + "_full", frame,
                     [(0, relative(b, (0, 0, *image.size))) for b in coords], "full")

    for i, row in enumerate(r for r in original if r["label"] == "defect_free"):
        with Image.open(RAW / (row["source"] + ".jpg")) as opened:
            image = opened.convert("RGB")
        split = row["split"]
        for scale in ((.13, .23) if split == "train" else (.22,)):
            view = position(image, float(row["x"]) * image.width, float(row["y"]) * image.height, scale)
            patch = image.crop(view).resize((416, 416), Image.Resampling.LANCZOS)
            save(split, f"clean_{i}_{round(scale*100)}", patch, [], "clean")
            if split == "train":
                textures.append(patch)

    for i in range(160):
        texture = textures[i % len(textures)]
        if i % 2:
            texture = texture.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        cx, cy = rng.uniform(30, 385), rng.uniform(30, 385)
        radius = math.exp(rng.uniform(math.log(2), math.log(18)))
        ry = radius * rng.uniform(.55, 1.5)
        points = [(cx + math.cos(angle) * radius * rng.uniform(.78, 1.16),
                   cy + math.sin(angle) * ry * rng.uniform(.78, 1.16))
                  for angle in (math.tau * n / 14 for n in range(14))]
        mask = Image.new("L", texture.size)
        brush = ImageDraw.Draw(mask)
        brush.polygon(points, fill=255)
        shade = texture.getpixel((round(cx), round(cy)))
        depth = rng.uniform(.18, .68)
        interior = Image.new("RGB", texture.size, tuple(round(v * depth) for v in shade))
        image = Image.composite(interior, texture, mask.filter(ImageFilter.GaussianBlur(.6)))
        x, y, x1, y1 = mask.getbbox()
        save("train", f"synthetic_{i:03}", image, [(0, [v/416 for v in (x, y, x1, y1)])], "synthetic")
    if any(sources[a] & sources[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Capture source crosses splits")
    replay = defaultdict(list)
    for f in sorted((ARCHIVE / "labels/train").glob("*.txt")):
        labels = f.read_text(encoding="utf-8").splitlines()
        if labels:
            replay[int(labels[0].split()[0])].append(f.stem)
    archive_images = {p.stem: p.absolute() for p in (ARCHIVE / "images/train").iterdir()}
    replay_paths = []
    for cls in range(5):
        names = sorted(name for name in replay[cls] if name in archive_images)
        replay_paths.extend(archive_images[name] for name in rng.sample(names, min(32, len(names))))
    for split in ("train", "val", "test"):
        choices = [out / row["image"] for row in records if row["split"] == split]
        if split == "train":
            choices += replay_paths
        (out / f"{split}.txt").write_text("\n".join(p.as_posix() for p in choices), encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names: [hole, horizontal, lines, stain, verticle]\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(Counter((r["split"], r["view"]) for r in records), "archive replay", len(replay_paths), flush=True)


def archive_controls():
    groups = defaultdict(list)
    for item in (ARCHIVE / "test_real.txt").read_text(encoding="utf-8").splitlines():
        image = Path(item)
        label = ARCHIVE / "labels/test" / (image.stem + ".txt")
        if not image.is_file() or not label.is_file():
            continue
        labels = []
        for line in label.read_text(encoding="utf-8").splitlines():
            cls, x, y, w, h = map(float, line.split())
            labels.append((int(cls), [x-w/2, y-h/2, x+w/2, y+h/2]))
        cls = labels[0][0] if labels else "clean"
        groups[cls].append(dict(image=str(image), split="archive", view=str(cls), boxes=labels))
    rng = random.Random(1229)
    return [record for group in groups.values() for record in rng.sample(group, min(18, len(group)))]


def same_opening(a, b):
    overlap = intersection(a, b)
    return overlap > 0 and overlap >= min(area(a), area(b)) * .50


def audit(dataset, weights, output, hole_weights=None, hole_threshold=.4):
    import onnxruntime as ort

    params = ort.SessionOptions()
    params.intra_op_num_threads = 3
    session = ort.InferenceSession(str(weights), params, providers=["CPUExecutionProvider"])
    hole_model = (ort.InferenceSession(str(hole_weights), params, providers=["CPUExecutionProvider"])
                  if hole_weights else None)
    records = json.loads((dataset / "manifest.json").read_text(encoding="utf-8")) + archive_controls()
    result = []
    for r in records:
        if r["split"] not in ("val", "test", "archive"):
            continue
        with Image.open(dataset / r["image"]) as original:
            scale = 416 / max(original.size)
            w, h = [round(v * scale) for v in original.size]
            x, y = (416-w)//2, (416-h)//2
            im = Image.new("RGB", (416, 416), (114, 114, 114))
            im.paste(original.resize((w,h), Image.Resampling.BILINEAR), (x, y))
        batch = np.asarray(im, np.float32).transpose(2,0,1)[None] / 255
        def predictions(model, threshold, only_holes=False):
            p = model.run(None, {model.get_inputs()[0].name: batch})[0][0].T
            labels = p[:, 4:].argmax(1)
            scores = p[:, 4:].max(1)
            found = []
            for index in np.argsort(-scores):
                if scores[index] < threshold or len(found) >= 20:
                    break
                cls = int(labels[index])
                if only_holes and cls != 0:
                    continue
                cx, cy, ww, hh = p[index, :4].tolist()
                normalized = [(cx-ww/2-x)/w, (cy-hh/2-y)/h, (cx+ww/2-x)/w, (cy+hh/2-y)/h]
                box = [min(1, max(0, v)) for v in normalized]
                if area(box) <= 0:
                    continue
                if any(c == cls and intersection(b, box) >= .5 * (area(b) + area(box) - intersection(b, box))
                       for c, b in found):
                    continue
                found.append((cls, box))
            return found

        found = predictions(session, .4)
        if hole_model:
            tight = predictions(hole_model, hole_threshold, True)
            added = [(c, t) for c, t in tight
                     if not any(existing == 0 and same_opening(t, b) for existing, b in found)]
            found = [(c, b) for c, b in found
                     if c not in (1, 3) or not any(
                         intersection(t, b) >= .75 * (area(t) + area(b) - intersection(t, b))
                         for _, t in added)] + added
        matches = []
        for cls, truth in r["boxes"]:
            best = 0
            for prediction, actual in found:
                if prediction != cls:
                    continue
                common = intersection(truth, actual)
                best = max(best, common / max(1e-10, area(truth) + area(actual) - common))
            matches.append(best)
        result.append(dict(r, iou=matches, false_hole=not matches and any(c == 0 for c, _ in found),
                           false_box=not matches and bool(found)))
    for split in ("val", "test"):
        for view in ("detail", "wide", "full", "clean"):
            selected = [r for r in result if r["split"] == split and r["view"] == view]
            iou = [v for r in selected for v in r["iou"]]
            print(split, view, "IoU >= .50", sum(v >= .5 for v in iou), "/", len(iou),
                  "any overlap", sum(v > 0 for v in iou), "false clean alarms", sum(r["false_hole"] for r in selected),
                  "of", len(selected), flush=True)
    for view in dict.fromkeys(r["view"] for r in result if r["split"] == "archive"):
        selected = [r for r in result if r["split"] == "archive" and r["view"] == view]
        iou = [v for r in selected for v in r["iou"]]
        print("archive", view, "IoU >= .50", sum(v >= .5 for v in iou), "/", len(iou),
              "false boxes", sum(r["false_box"] for r in selected), "of", len(selected), flush=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "train", "audit"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--report", type=Path, default=RUN / "baseline.json")
    parser.add_argument("--hole-model", type=Path)
    parser.add_argument("--hole-threshold", type=float, default=.4)
    args = parser.parse_args()
    dataset = RUN / "dataset"
    if args.action == "build":
        build(dataset)
    elif args.action == "audit":
        audit(dataset, args.weights or ROOT / "static/fabric_yolo.onnx", args.report,
              args.hole_model, args.hole_threshold)
    else:
        os.environ["YOLO_CONFIG_DIR"] = str(RUN / "config")
        os.environ["YOLO_AUTOINSTALL"] = "false"
        import torch
        from ultralytics import YOLO, settings

        torch.set_num_threads(5)
        settings.update({"sync": False})
        model = YOLO(args.weights or ROOT / "data/yolo/runs/fabric/weights/best.pt")
        model.train(data=str(dataset / "data.yaml"), epochs=args.epochs, imgsz=416, batch=8,
                    device="cpu", workers=0, amp=False, plots=False, freeze=10, lr0=.003,
                    optimizer="AdamW", mosaic=0, mixup=0, scale=.15, translate=.08,
                    fliplr=.5, flipud=.5, seed=1229, project=str(RUN), name="fit")
        trained = YOLO(RUN / "fit/weights/best.pt")
        model_path = Path(trained.export(format="onnx", imgsz=416, opset=17, simplify=False, dynamic=False))
        audit(dataset, model_path, RUN / "candidate.json")
