"""Exploratory real-textile proxy check for the synthetic greige classifier.

AFID clean crops and held-out segmentation hole crops are real textile photos,
but they are not verified images of the target mill's greige inspection line.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, default=ROOT / "experiments/greige_15")
args = parser.parse_args()
RUN = args.run
classes = json.loads((RUN / "classes.json").read_text())
model = mobilenet_v3_small(weights=None)
model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(classes))
model.load_state_dict(torch.load(RUN / "model.pt", map_location="cpu", weights_only=True))
model.eval()
torch.set_grad_enabled(False)
mean = np.array([0.485, 0.456, 0.406], np.float32)
std = np.array([0.229, 0.224, 0.225], np.float32)


def predict(path, centre_crop=False):
    with Image.open(path) as original:
        image = original.convert("RGB")
    if centre_crop:
        w, h = image.size
        side = min(w, h)
        image = image.crop(((w-side)//2, (h-side)//2, (w+side)//2, (h+side)//2))
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    array = np.asarray(image, np.float32) / 255
    x = torch.from_numpy(np.ascontiguousarray(((array-mean)/std).transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        probability = torch.softmax(model(x), 1)[0].numpy()
    index = int(probability.argmax())
    return classes[index], round(float(probability[index]), 4)


groups = {
    "clean_afid_real_proxy": ("defect_free", sorted((ROOT / "data/afid_clean").glob("*.png")), True),
    "hole_seg_real_holdout": ("hole", sorted((ROOT / "data/test/hole").glob("seg_*.jpg")), False),
    "broken_end_aitex_real_holdout": ("broken_end", sorted((ROOT / "data/test/broken_end").glob("*.jpg")), False),
}
report = {"scope": "exploratory real textile proxy; target mill greige performance unmeasured", "groups": {}}
for group, (truth, files, crop) in groups.items():
    counts = Counter()
    mistakes = []
    for file in files:
        label, confidence = predict(file, crop)
        counts[label] += 1
        if label != truth:
            mistakes.append({"file": str(file.relative_to(ROOT)), "predicted": label, "confidence": confidence})
    report["groups"][group] = {"true_class": truth, "total": len(files), "correct": counts[truth],
                               "predictions": dict(counts), "mistakes": mistakes}
    print(group, f"{counts[truth]}/{len(files)} correct", dict(counts), flush=True)
(RUN / "real_proxy_evaluation.json").write_text(json.dumps(report, indent=2))
