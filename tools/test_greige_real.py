"""Evaluate a saved classifier on the existing held-out real-photo test split."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

from train_greige_mixed import Images, REAL_CLASSES, real_items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("experiments/greige_15_afid_continued"))
    args = parser.parse_args()
    classes = json.loads((args.run / "classes.json").read_text())
    items = real_items("test")
    transform = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    loader = DataLoader(Images(items, classes, transform), batch_size=64, shuffle=False)
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(torch.load(args.run / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    rows = []
    with torch.no_grad():
        for x, _ in loader:
            probabilities = model(x).softmax(1)
            confidence, prediction = probabilities.max(1)
            for guess, conf in zip(prediction.tolist(), confidence.tolist()):
                path, truth = items[len(rows)]
                rows.append({"path": str(path), "truth": truth, "prediction": classes[guess],
                             "confidence": round(conf, 4)})
    output = args.run / "real_test_predictions.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name in REAL_CLASSES:
        subset = [r for r in rows if r["truth"] == name]
        correct = sum(r["prediction"] == name for r in subset)
        print(f"{name}: {correct}/{len(subset)} recall={correct / len(subset):.3f}")
    correct = sum(r["truth"] == r["prediction"] for r in rows)
    print(f"overall: {correct}/{len(rows)} accuracy={correct / len(rows):.3f}")
    print(output)


if __name__ == "__main__":
    main()
