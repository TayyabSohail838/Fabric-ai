"""Record visible dark openings and classifier scores on sampled IMG_7289 frames."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "real_greige_samples/IMG_7289_2026-12-17/frames_unreviewed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "experiments/greige_15_afid_continued")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/img7289_baseline")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    classes = json.loads((args.run / "classes.json").read_text())
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(torch.load(args.run / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    transform = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    rows = []
    for i, path in enumerate(sorted(FRAMES.glob("*.jpg"))):
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        rgb = np.asarray(image)
        small = cv2.resize(rgb, (540, 960), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        mask = (gray < 65).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = sorted((c for c in contours if cv2.contourArea(c) > 400),
                            key=cv2.contourArea, reverse=True)
        if candidates:
            x, y, w, h = cv2.boundingRect(candidates[0])
            box = (x * 4, y * 4, (x + w) * 4, (y + h) * 4)
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            crop = image.crop((max(0, min(1904, cx - 128)), max(0, min(3584, cy - 128)),
                               max(256, min(2160, cx + 128)), max(256, min(3840, cy + 128))))
            with torch.no_grad():
                probability = model(transform(crop).unsqueeze(0)).softmax(1)[0]
            confidence, prediction = probability.max(0)
            label, score = classes[int(prediction)], round(float(confidence), 4)
            area = int(cv2.contourArea(candidates[0]) * 16)
        else:
            box, label, score, area = (None, None, None, None)
        rows.append({"frame": path.name, "timestamp_seconds": i * 0.5,
                     "opening_box_xyxy": box, "dark_area_px": area,
                     "classifier_prediction_at_opening": label, "confidence": score})
    with (args.out / "opening_review.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"frames": len(rows), "opening_candidate_frames": sum(r["opening_box_xyxy"] is not None for r in rows),
                      "predictions": {name: sum(r["classifier_prediction_at_opening"] == name for r in rows)
                                      for name in classes}, "output": str(args.out / "opening_review.csv")}, indent=2))


if __name__ == "__main__":
    main()
