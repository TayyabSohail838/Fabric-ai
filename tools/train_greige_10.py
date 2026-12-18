"""Train an isolated 11-class greige classifier on the synthetic set.

Validation is synthetic and grouped by source photograph. It is a pipeline
check, not a measurement of real mill performance. No live app files change.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
BASE_CLASSES = ["defect_free", "hole", "broken_end", "broken_pick", "slub", "knot",
                "oil_stain", "double_weft", "foreign_fibre", "weft_bar", "reed_mark"]
DESIGN_ADDITIONS = ["snag", "neps", "float", "thin_place", "crease_mark"]


class Images(Dataset):
    def __init__(self, root, rows, classes, transform):
        self.root, self.rows, self.classes, self.transform = root, rows, classes, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            x = self.transform(image.convert("RGB"))
        return x, self.classes.index(row["label"])


def split(rows):
    # Every generated crop of one source stays on the same side of the split.
    train, val = [], []
    for row in rows:
        bucket = int(hashlib.sha256(row["source"].encode()).hexdigest()[:8], 16) % 10
        (val if bucket < 2 else train).append(row)
    return train, val


@torch.no_grad()
def evaluate(model, loader, classes):
    model.eval()
    matrix = np.zeros((len(classes), len(classes)), np.int64)
    for x, y in loader:
        predicted = model(x).argmax(1)
        for truth, guess in zip(y.tolist(), predicted.tolist()):
            matrix[truth, guess] += 1
    tp = np.diag(matrix)
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    per_class = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(per_class.mean()), per_class, matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/synthetic_greige_10")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/greige_10")
    ap.add_argument("--backbone", type=Path, default=ROOT / "data/mnv3s_synth2.pt")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--fine-tune", action="store_true", help="update the backbone too; slower")
    args = ap.parse_args()
    if args.epochs < 1 or args.batch < 1:
        ap.error("epochs and batch must be positive")
    torch.manual_seed(0)
    with (args.data / "manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    found = set(r["label"] for r in rows)
    if found == set(BASE_CLASSES):
        classes = BASE_CLASSES
    elif found == set(BASE_CLASSES + DESIGN_ADDITIONS):
        classes = BASE_CLASSES + DESIGN_ADDITIONS
    else:
        ap.error("manifest classes do not match the supported 10- or 15-defect sets")
    train, val = split(rows)
    for name, part in (("train", train), ("synthetic_val", val)):
        counts = Counter(r["label"] for r in part)
        if any(counts[c] < 5 for c in classes):
            ap.error(f"{name} needs at least five images per class; got {counts}")
        print(name, len(part), dict(counts), flush=True)
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.75, 1.0)),
                          T.RandomHorizontalFlip(), T.ColorJitter(0.12, 0.12, 0.08),
                          T.ToTensor(), T.Normalize(mean, std)])
    val_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean, std)])
    train_loader = DataLoader(Images(args.data, train, classes, train_tf), batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(Images(args.data, val, classes, val_tf), batch_size=64, num_workers=0)

    model = mobilenet_v3_small(weights=None)
    if args.backbone.is_file():
        state = torch.load(args.backbone, map_location="cpu", weights_only=True)
        state.pop("classifier.3.weight", None)
        state.pop("classifier.3.bias", None)
        model.load_state_dict(state, strict=False)
        print("loaded fabric backbone", args.backbone, flush=True)
    else:
        ap.error(f"backbone checkpoint missing: {args.backbone}")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    if not args.fine_tune:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.fine_tune:
            model.features.eval()
        start, total = time.time(), 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        f1, per_class, matrix = evaluate(model, val_loader, classes)
        result = {"epoch": epoch, "train_loss": total / len(train), "synthetic_val_macro_f1": f1,
                  "synthetic_val_per_class_f1": dict(zip(classes, per_class.tolist())),
                  "synthetic_val_confusion": matrix.tolist()}
        history.append(result)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), args.out / "model.pt")
        (args.out / "metrics.json").write_text(json.dumps({"validation": "synthetic source-group holdout; not real mill performance", "history": history}, indent=2))
        print(f"epoch {epoch}: loss {result['train_loss']:.3f}, synthetic val macro-F1 {f1:.3f}, {time.time()-start:.0f}s", flush=True)
    (args.out / "classes.json").write_text(json.dumps(classes, indent=2))
    print("saved isolated checkpoint to", args.out / "model.pt", flush=True)


if __name__ == "__main__":
    main()
