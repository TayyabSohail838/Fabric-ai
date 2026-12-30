"""Measure distinct pinhole marks on entire camera frames using verified boxes."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_pinhole import open_model
from sqa_multi_holes import samples
from train_pinhole import BORDER, LONG_EDGE, ROOT, read_image, tensor
from train_spot_review import OUT, patch


def propose(image, detector, review, greige):
    h,w = image.shape[:2]
    scale = min(1, LONG_EDGE / max(w,h))
    view = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    heat = detector.run(None, {"image": tensor(view[None]).numpy()})[0][0,0]
    height, width = heat.shape
    region = heat[BORDER:-BORDER,BORDER:-BORDER]
    candidates, patches, crops = [], [], []
    for _ in range(24):
        _, value, _, (col, row) = cv2.minMaxLoc(region)
        if value < .4:
            break
        region[max(0,row-9):row+10, max(0,col-9):col+10] = -100
        x, y = col+BORDER, row+BORDER
        candidates.append(dict(x=x/width, y=y/height, heat=float(1/(1+np.exp(-value)))))
        patches.append(patch(view, x, y, 48))
        side = round(min(w,h)*.23)
        top = round(np.clip(y/height*h-side/2, 0, h-side))
        left = round(np.clip(x/width*w-side/2, 0, w-side))
        crops.append(cv2.resize(image[top:top+side,left:left+side], (224,224)))
    if candidates:
        def predict(session, batch):
            scores = session.run(None, {session.get_inputs()[0].name: batch})[0]
            probs = np.exp(scores - scores.max(axis=1,keepdims=True))
            return probs / probs.sum(axis=1, keepdims=True)
        scores = predict(review, tensor(np.stack(patches)).numpy())
        normalized = (np.stack(crops)/np.float32(255) - np.float32([.485,.456,.406])) / np.float32([.229,.224,.225])
        wider = predict(greige, normalized.transpose(0,3,1,2))
        for item, spot, crop in zip(candidates, scores, wider):
            item.update(hole=float(spot[1]), nep=float(spot[2]), crop=float(crop[1]))
    return candidates


def summarize(rows, rule):
    totals = {}
    for row in rows:
        s = totals.setdefault(row["kind"], dict(frames=0, targets=0, found=0, extra=0, exact=0))
        truth = list(row["truth"])
        s["targets"] += len(truth)
        s["frames"] += 1
        extra = 0
        for p in rule(row["candidates"]):
            for box in truth:
                a,b,c,d = box
                dx = max(0, a-p["x"], p["x"]-c) * row["width"]
                dy = max(0, b-p["y"], p["y"]-d) * row["height"]
                if np.hypot(dx,dy) <= 4:
                    truth.remove(box)
                    s["found"] += 1
                    break
            else:
                extra += 1
        s["extra"] += extra
        s["exact"] += int(not truth and not extra)
    return totals


def original(items):
    valid = [p for p in items[:8] if p["heat"] >= .8 and p["crop"] >= .85]
    return sorted(valid, key=lambda p: -p["heat"]*p["crop"])[:1]


def proposed(items, cutoff, floor, minimum):
    return [p for p in items if p["heat"] >= floor and p["hole"] >= cutoff and p["crop"] >= minimum]


def main(out):
    detector = open_model(ROOT / "static/pinhole_camera.onnx")
    review = open_model(out / "review.onnx")
    greige = open_model(ROOT / "static/greige_holes_20261229.onnx")
    report = {}
    for split in ("val", "test"):
        rows = []
        for path, kind, truth in samples(split):
            if kind not in ("full","clean","real_neps","three","tufts"):
                continue
            rgb = read_image(path)
            scale = min(1, LONG_EDGE / max(rgb.shape))
            rows.append(dict(image=path.name, kind=kind, truth=truth,
                             width=round(rgb.shape[1]*scale), height=round(rgb.shape[0]*scale),
                             candidates=propose(rgb,detector,review,greige)))
        if split == "val":
            options = []
            for cutoff in (.3,.5,.65,.75,.85,.9,.95,.98):
                for floor in (.65,.8,.9,.95):
                    for minimum in (0,.15,.45,.7,.85):
                        counts = summarize(rows, lambda items: proposed(items,cutoff,floor,minimum))
                        score = sum((v["found"] - 1.25*v["extra"]) / max(v["targets"],v["frames"])
                                    for v in counts.values())
                        options.append((score,cutoff,floor,minimum))
            _, *gate = max(options)
        old, new = summarize(rows, original), summarize(rows, lambda items: proposed(items,*gate))
        report[split] = dict(gate=gate,old=old,new=new,rows=rows)
        (out / "sqa.json").write_text(json.dumps(report,indent=2))
        print(split, gate, old, new, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out)
