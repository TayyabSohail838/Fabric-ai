"""Compare one-to-one hole detections, including misses, duplicates and false alarms."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from compare_pinhole import open_model
from train_multi_holes import DATASET, OUT, ROOT
from train_pinhole import read_image, tensor
from train_spot_review import patch
from yolo_hole_localization import area, intersection, same_opening


def iou(a, b):
    common = intersection(a, b)
    return common / max(1e-9, area(a)+area(b)-common)


def samples(split):
    for row in json.loads((DATASET / "manifest.json").read_text()):
        if row["split"] == split:
            yield DATASET / row["image"], row["view"], [b for c,b in row["boxes"] if c == 0]
    for row in json.loads((OUT / "manifest.json").read_text()):
        if row["split"] == split:
            image = OUT / row["image"]
            kind = "public" if image.name.startswith("garment") else "three" if row["boxes"] else "tufts"
            yield image, kind, row["boxes"]
    for path in (ROOT / "data/greige_real_extra" / split / "neps").glob("*.jpg"):
        yield path, "real_neps", []


def predict(model, image):
    height, width = image.shape[:2]
    ratio = 416 / max(width, height)
    w, h = round(width*ratio), round(height*ratio)
    left, top = (416-w)//2, (416-h)//2
    padded = np.full((416,416,3), 114, np.uint8)
    padded[top:top+h, left:left+w] = cv2.resize(image, (w,h))
    batch = padded.transpose(2,0,1)[None].astype(np.float32) / 255
    result = model.run(None, {model.get_inputs()[0].name: batch})[0][0].T
    keep = (result[:,4] >= .04) & (result[:,4:].argmax(1) == 0)
    found = []
    for row in sorted(result[keep], key=lambda row: -row[4]):
        x,y,bw,bh,confidence = map(float, row[:5])
        box = np.clip([(x-left-bw/2)/w, (y-top-bh/2)/h,
                       (x-left+bw/2)/w, (y-top+bh/2)/h], 0, 1).tolist()
        if area(box) and all(iou(box, other) < .5 for _,other in found):
            found.append((confidence, box))
    return found[:40]


def hits(truth, boxes, threshold):
    remaining = list(truth)
    for box in boxes:
        if not remaining:
            break
        best = max(remaining, key=lambda target: iou(target, box))
        if iou(best, box) >= threshold:
            remaining.remove(best)
    return len(truth) - len(remaining)


def review_candidates(model, image, boxes):
    crops = []
    for a,b,c,d in boxes:
        side = max(32, min(144, 416*max(c-a,d-b)*4))
        crops.append(patch(image,(a+c)*208,(b+d)*208,side))
    if not crops:
        return []
    logits = model.run(None, {"image": tensor(np.stack(crops)).numpy()})[0]
    scores = np.exp(logits-logits.max(axis=1, keepdims=True))
    return (scores[:,1]/scores.sum(axis=1)).tolist()


def summarize(rows, method, cutoff, minimum=0):
    groups = defaultdict(lambda: dict(frames=0, targets=0, found=0, matched50=0, extra=0, exact=0))
    for row in rows:
        counts = groups[row["kind"]]
        truth = row["truth"]
        boxes = []
        for key, limit in (("base",.4),(method,cutoff)):
            for i,(conf,box) in enumerate(row[key]):
                if conf < limit:
                    continue
                if minimum and row[key+"_review"][i] < minimum:
                    continue
                if not any(same_opening(other,box) for other in boxes):
                    boxes.append(box)
        n = hits(truth, boxes, .25)
        counts["frames"] += 1
        counts["targets"] += len(truth)
        counts["found"] += n
        counts["matched50"] += hits(truth, boxes, .5)
        counts["extra"] += len(boxes)-n
        counts["exact"] += int(n == len(truth) == len(boxes))
    return groups


def run(weights, folder, review):
    sessions = {key: open_model(path) for key,path in {
        "base": ROOT / "static/fabric_yolo.onnx", "old": ROOT / "static/fabric_yolo_holes.onnx",
        "new": weights}.items()}
    report = {}
    verifier = open_model(review)
    for split in ("val", "test"):
        rows = []
        for image, kind, truth in samples(split):
            rgb = read_image(image)
            row = dict(file=image.name, kind=kind, truth=truth,
                       **{key: predict(model, rgb) for key, model in sessions.items()})
            scaled = cv2.resize(rgb, (416,416))
            for key in ("base","new"):
                row[key+"_review"] = review_candidates(verifier,scaled,[box for _,box in row[key]])
            rows.append(row)
        if split == "val":
            def quality(choice):
                stats = summarize(rows, "new", *choice)
                return sum((v["found"] + .4*v["matched50"] + .35*v["exact"] - 1.25*v["extra"]) /
                           max(1, v["targets"], v["frames"]) for v in stats.values())
            choices = [(c,m) for c in (.08,.12,.16,.2,.25,.3,.35,.4,.45,.5,.55,.6)
                       for m in (0,.05,.10,.2,.35,.5,.65)]
            cutoff, minimum = max(choices, key=quality)
            print("Selected on validation", cutoff, minimum, flush=True)
        report[split] = dict(cutoff=cutoff, minimum=minimum, verifier=str(review), old=summarize(rows,"old",.55),
                             new=summarize(rows,"new",cutoff,minimum), predictions=rows)
        for kind, data in report[split]["new"].items():
            before = report[split]["old"][kind]
            print(split, kind, before["found"], "->", data, flush=True)
        (folder / "sqa.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT / "fit")
    parser.add_argument("--review", type=Path, default=ROOT / "experiments/spot_review/review.onnx")
    args = parser.parse_args()
    run(args.folder / "weights/best.onnx", args.folder, args.review)
