"""Check clean-vs-defect thresholds using real validation, then real test.

This is exploratory: the available real test set is not a target-mill roll
holdout, and most defect classes have too few distinct photos.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "experiments/greige_15_real_extra"
CLASSES = json.loads((RUN / "classes.json").read_text())
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
MODEL = mobilenet_v3_small(weights=None)
MODEL.classifier[3] = nn.Linear(MODEL.classifier[3].in_features, len(CLASSES))
MODEL.load_state_dict(torch.load(RUN / "model.pt", map_location="cpu", weights_only=True))
MODEL.eval()
torch.set_grad_enabled(False)


def items(split):
    labels = ("defect_free", "hole", "broken_end", "broken_pick", "neps", "oil_stain", "knot", "crease_mark")
    for root in (ROOT / "data" / split, ROOT / "data/greige_real_extra" / split):
        for label in labels:
            for path in sorted((root / label).glob("*.jpg")):
                if not path.name.startswith("synth_"):
                    yield path, label


def scores(split):
    results = []
    for path, label in items(split):
        with Image.open(path) as image:
            x = TF(image.convert("RGB")).unsqueeze(0)
        probability = torch.softmax(MODEL(x), dim=1)[0]
        results.append((label, float(1 - probability[0])))
    return results


def afid_clean_scores():
    results = []
    for path in sorted((ROOT / "data/afid_clean").glob("*.png")):
        with Image.open(path) as original:
            image = original.convert("RGB")
            w, h = image.size
            side = min(w, h)
            image = image.crop(((w-side)//2, (h-side)//2, (w+side)//2, (h+side)//2))
            x = TF(image).unsqueeze(0)
        probability = torch.softmax(MODEL(x), dim=1)[0]
        results.append(("defect_free", float(1 - probability[0])))
    return results


def metrics(rows, threshold):
    clean = [score for label, score in rows if label == "defect_free"]
    defect = [score for label, score in rows if label != "defect_free"]
    return {"threshold": threshold, "clean_total": len(clean),
            "false_alarms": sum(score >= threshold for score in clean),
            "defect_total": len(defect), "detected_defects": sum(score >= threshold for score in defect)}


val, test, afid = scores("val"), scores("test"), afid_clean_scores()
clean_val = sorted((score for label, score in val if label == "defect_free"), reverse=True)
# Choose the lowest threshold that permits at most 1% false alarms on clean
# validation photos. The test split plays no role in threshold selection.
allow = max(0, int(len(clean_val) * 0.01))
calibrated = min(1.0, clean_val[allow] + 1e-6) if allow < len(clean_val) else 0.0
report = {"scope": "exploratory real textile binary flag; not target-mill validated",
          "calibration": "at most 1% clean false alarms on real validation",
          "validation": [metrics(val, t) for t in (0.5, 0.8, 0.95, calibrated)],
          "test": [metrics(test, t) for t in (0.5, 0.8, 0.95, calibrated)],
          "afid_clean_external_source": [metrics(afid, t) for t in (0.5, 0.8, 0.95, calibrated)]}
(RUN / "binary_thresholds.json").write_text(json.dumps(report, indent=2))
for name in ("validation", "test", "afid_clean_external_source"):
    print(name, flush=True)
    for row in report[name]:
        print(row, flush=True)
