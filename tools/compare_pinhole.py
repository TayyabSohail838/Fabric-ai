"""Compare the active inspection classifiers and a trained pinhole detector on the same images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from train_pinhole import (
    ANNOTATIONS, BORDER, CAMERAS, LONG_EDGE, ROOT, Pinhole, read_rows,
    real_scores, real_views, summary, synthetic_scores, tensor,
)


def open_model(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def whole_image_score(session, image, greige=False):
    resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) / 255 - np.float32([.485, .456, .406]))
    rgb = (normalized / np.float32([.229, .224, .225])).transpose(2, 0, 1)
    batch = np.stack((rgb, rgb[:, :, ::-1], rgb[:, ::-1, :])) if not greige else rgb[None]
    logits = session.run(None, {session.get_inputs()[0].name: batch})[0]
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores = (scores / scores.sum(axis=1, keepdims=True)).mean(axis=0)
    if greige:
        index = int(scores.argmax())
    elif 1 - scores[0] >= .6:
        index = int(scores[1:].argmax()) + 1
    else:
        index = 0 if scores[0] >= .6 else -1
    return index, float(scores[1])


def verify_candidates(detector, classifier, image, holes):
    """Recheck the strongest separated heatmap peaks using local greige crops."""
    h, w = image.shape[:2]
    scale = min(1, LONG_EDGE / max(w, h))
    view = image if scale == 1 else cv2.resize(image, (round(w * scale), round(h * scale)),
                                               interpolation=cv2.INTER_AREA)
    heat = detector.run(["heat"], {"image": tensor(view[None]).numpy()})[0][0, 0]
    region = heat[BORDER:-BORDER, BORDER:-BORDER].copy()
    hh, ww = heat.shape
    side = round(min(w, h) * .23)
    candidates = []
    for _ in range(8):
        dy, dx = np.unravel_index(region.argmax(), region.shape)
        logits = float(region[dy, dx])
        if logits < 0:
            break
        region[max(0, dy - 9):dy + 10, max(0, dx - 9):dx + 10] = -np.inf
        x, y = (dx + BORDER) / ww, (dy + BORDER) / hh
        left = round(np.clip(x * w - side / 2, 0, w - side))
        top = round(np.clip(y * h - side / 2, 0, h - side))
        _, score = whole_image_score(classifier, image[top:top + side, left:left + side], greige=True)
        candidates.append(dict(x=x, y=y, heat_score=float(1 / (1 + np.exp(-logits))), crop_score=score,
                               localized=any(np.hypot((x - hx) * ww, (y - hy) * hh) <= 12
                                             for hx, hy in holes)))
    return candidates


def select_candidate(row, floor, cutoff):
    above = [p for p in row["proposals"] if p["heat_score"] >= floor and p["crop_score"] >= cutoff]
    return max(above, key=lambda p: p["heat_score"] * p["crop_score"], default=None)


def compare_synthetic(run, dataset, threshold):
    records = read_rows(dataset / "val.csv")
    for row in records:
        for key in ("x", "y", "radius"):
            row[key] = float(row[key])
    torch.set_num_threads(4)
    model = Pinhole()
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    with np.load(dataset / "val.npz") as data:
        scores = synthetic_scores(model.eval(), data["images"], records)
    return {camera: summary([r for r in scores if r["camera"] == camera], threshold, synthetic=True)
            for camera in CAMERAS if any(r["camera"] == camera for r in scores)}


def compare(raw, run):
    rows = read_rows(ANNOTATIONS)
    main = open_model(ROOT / "static/fabric_model.onnx")
    greige = open_model(ROOT / "static/greige_holes_20261229.onnx")
    pinhole = open_model(run / "pinhole.onnx")
    threshold = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["threshold"]
    report = {}
    gate = None
    for split in ("val", "test", "audit"):
        views = real_views(raw, rows, split, sqa=split == "audit")
        marks = real_scores(lambda x: pinhole.run(["heat"], {"image": x})[0], views)
        details = []
        for view, mark in zip(views, marks, strict=True):
            _, _, pixels, points = view
            main_index, main_score = whole_image_score(main, pixels)
            greige_index, greige_score = whole_image_score(greige, pixels, greige=True)
            proposals = verify_candidates(pinhole, greige, pixels, points)
            mark.update(has_hole=bool(points), main_hole=main_index == 1,
                        main_hole_score=main_score, greige_hole=greige_index == 1,
                        greige_hole_score=greige_score,
                        pinhole_hole=mark["score"] >= threshold,
                        combined_hole=main_index == 1 or mark["score"] >= threshold,
                        proposals=proposals)
            details.append(mark)
        if split == "val":
            choices = []
            for floor in (.5, .6, .7, .8, .9):
                for cutoff in (.65, .75, .85, .9, .95, .98):
                    found = sum(1 if p["localized"] else -2 for r in details
                                if (p := select_candidate(r, floor, cutoff)))
                    choices.append((found, floor, cutoff))
            _, floor, cutoff = max(choices)
            gate = (floor, cutoff)
        for mark in details:
            selected = select_candidate(mark, *gate)
            mark.update(verified_hole=selected is not None,
                        verified_localized=bool(selected and selected["localized"]),
                        verified_candidate=selected,
                        main_or_verified_hole=mark["main_hole"] or selected is not None)
        totals = {}
        for method in ("main", "greige", "pinhole", "combined", "verified", "main_or_verified"):
            totals[method] = dict(
                detected=sum(r[method + "_hole"] and r["has_hole"] for r in details),
                false_holes=sum(r[method + "_hole"] and not r["has_hole"] for r in details))
        report[split] = dict(positive=sum(r["has_hole"] for r in details),
                             negative=sum(not r["has_hole"] for r in details),
                             verified_localized=sum(r["verified_localized"] for r in details),
                             verified_recoveries=sum(r["verified_localized"] and not r["main_hole"]
                                                     for r in details),
                             gate=dict(heat=gate[0], greige_crop=gate[1]),
                             totals=totals, predictions=details)
        print(split, report[split]["positive"], report[split]["negative"], totals, flush=True)
    dataset = run if (run / "val.npz").is_file() else ROOT / "experiments/pinhole_camera"
    report["synthetic_camera_validation"] = compare_synthetic(run, dataset, threshold)
    print("validation by camera", report["synthetic_camera_validation"], flush=True)
    (run / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "tmp/holes_drive")
    parser.add_argument("--run", type=Path, default=ROOT / "experiments/pinhole_camera")
    args = parser.parse_args()
    compare(args.raw, args.run)
