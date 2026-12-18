"""Fine-tune the 16-class experiment with available real labeled photos.

The original classification split covers clean, hole and broken_end. A separate
archive extraction adds five exact-match real labels. Model selection uses
real validation for available labels plus a source-grouped synthetic holdout. The real test split is used
only after training. Nothing is installed in the live app.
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
REAL_CLASSES = ("defect_free", "hole", "broken_end", "broken_pick", "neps",
                "oil_stain", "knot", "crease_mark")


class Images(Dataset):
    def __init__(self, items, classes, transform):
        self.items, self.classes, self.transform = items, classes, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), self.classes.index(label)


def synthetic_items(root):
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    train, val = [], []
    for row in rows:
        bucket = int(hashlib.sha256(row["source"].encode()).hexdigest()[:8], 16) % 10
        (val if bucket < 2 else train).append((root / row["path"], row["label"]))
    return train, val


def real_items(split, exclude_overlapping=False):
    originals = [(path, label) for label in REAL_CLASSES
                 for path in sorted((ROOT / "data" / split / label).glob("*.jpg"))
                 if not path.name.startswith("synth_")]
    additions = [(path, label) for label in REAL_CLASSES
                 for path in sorted((ROOT / "data/greige_real_extra" / split / label).glob("*.jpg"))]
    if exclude_overlapping and split != "train":
        with (ROOT / "data/manifest.csv").open(encoding="utf-8", newline="") as file:
            trained_groups = {row["group"] for row in csv.DictReader(file) if row["split"] == "train"}
        with (ROOT / "data/greige_real_extra/manifest.csv").open(encoding="utf-8", newline="") as file:
            excluded = {ROOT / "data/greige_real_extra" / Path(row["path"].replace("\\", "/"))
                        for row in csv.DictReader(file)
                        if row["assigned_split"] == split and row["group"] in trained_groups}
        additions = [(path, label) for path, label in additions if path not in excluded]
    return originals + additions


@torch.no_grad()
def evaluate(model, loader, classes):
    model.eval()
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for x, y in loader:
        prediction = model(x).argmax(1)
        for truth, guess in zip(y.tolist(), prediction.tolist()):
            matrix[truth, guess] += 1
    tp = np.diag(matrix)
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return matrix, f1


def summary(matrix, f1, classes, scoped):
    ids = [classes.index(name) for name in scoped]
    return {"total": int(matrix[ids].sum()),
            "accuracy": float(tp_sum(matrix, ids) / max(matrix[ids].sum(), 1)),
            "macro_f1": float(f1[ids].mean()),
            "per_class_f1": {classes[i]: float(f1[i]) for i in ids},
            "per_class_recall": {classes[i]: float(matrix[i, i] / max(matrix[i].sum(), 1)) for i in ids},
            "confusion": matrix.tolist()}


def tp_sum(matrix, ids):
    return sum(int(matrix[i, i]) for i in ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", type=Path, default=ROOT / "data/synthetic_greige_15")
    parser.add_argument("--extra-synthetic", type=Path,
                        help="additional training-only synthetic set with manifest.csv")
    parser.add_argument("--init", type=Path, default=ROOT / "experiments/greige_15_mixed/model.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/greige_15_real_extra")
    parser.add_argument("--afid", type=Path, help="source-grouped extra clean fabric split")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--real-weight", type=float, default=1.0,
                        help="sampling weight multiplier for real labeled training photos")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="train only the classifier to reduce memory use")
    parser.add_argument("--exclude-overlap", action="store_true",
                        help="exclude validation/test extra crops sharing a base training source group")
    args = parser.parse_args()
    classes = json.loads((ROOT / "experiments/greige_15/classes.json").read_text())
    torch.manual_seed(1)
    torch.set_num_threads(4)
    synthetic_train, synthetic_val = synthetic_items(args.synthetic)
    if args.extra_synthetic:
        with (args.extra_synthetic / "manifest.csv").open(encoding="utf-8", newline="") as file:
            extra_rows = list(csv.DictReader(file))
        for row in extra_rows:
            if not row["path"].replace("\\", "/").startswith(f"train/{row['label']}/"):
                parser.error(f"extra synthetic item is not training-only: {row['path']}")
            if row["label"] not in classes:
                parser.error(f"unknown extra synthetic label: {row['label']}")
        synthetic_train += [(args.extra_synthetic / row["path"], row["label"])
                            for row in extra_rows]
    real_train = real_items("train")
    real_val = real_items("val", exclude_overlapping=args.exclude_overlap)
    real_test = real_items("test", exclude_overlapping=args.exclude_overlap)
    if any(not any(label == c for _, label in part) for part in (real_train, real_val, real_test) for c in REAL_CLASSES):
        parser.error("real train, validation and test splits need all three labeled classes")
    afid_train = [(path, "defect_free") for path in sorted((args.afid / "train/defect_free").glob("*.jpg"))] if args.afid else []
    afid_val = [(path, "defect_free") for path in sorted((args.afid / "val/defect_free").glob("*.jpg"))] if args.afid else []
    afid_test = [(path, "defect_free") for path in sorted((args.afid / "test/defect_free").glob("*.jpg"))] if args.afid else []
    if args.afid and any(not part for part in (afid_train, afid_val, afid_test)):
        parser.error("AFID needs train, val and test clean images")
    train = synthetic_train + real_train + afid_train
    print("train synthetic", len(synthetic_train), "real", len(real_train), flush=True)
    print("validation synthetic", len(synthetic_val), "real", len(real_val), flush=True)
    print("test real", len(real_test), "excluded source overlap", args.exclude_overlap, flush=True)
    if args.afid:
        print("AFID clean source-group split", len(afid_train), len(afid_val), len(afid_test), flush=True)
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.85, 1.0)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.12, 0.12, 0.08), T.ToTensor(), T.Normalize(mean, std)])
    eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean, std)])
    real_paths = {path for path, _ in real_train}
    factors = [8.0 if args.afid and path.is_relative_to(args.afid)
               else args.real_weight if path in real_paths
               else 1.0 for path, _ in train]
    class_totals = Counter()
    for (_, label), factor in zip(train, factors):
        class_totals[label] += factor
    weights = [factor / class_totals[label] for (_, label), factor in zip(train, factors)]
    sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    loader = DataLoader(Images(train, classes, train_tf), batch_size=args.batch, sampler=sampler, num_workers=0)
    synth_loader = DataLoader(Images(synthetic_val, classes, eval_tf), batch_size=64, num_workers=0)
    real_loader = DataLoader(Images(real_val, classes, eval_tf), batch_size=64, num_workers=0)
    test_loader = DataLoader(Images(real_test, classes, eval_tf), batch_size=64, num_workers=0)
    afid_val_loader = DataLoader(Images(afid_val, classes, eval_tf), batch_size=64, num_workers=0) if args.afid else None
    afid_test_loader = DataLoader(Images(afid_test, classes, eval_tf), batch_size=64, num_workers=0) if args.afid else None
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    if args.freeze_backbone:
        model.features.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "classes.json").write_text(json.dumps(classes, indent=2))
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_backbone:
            model.features.eval()
        start, total = time.time(), 0.0
        for batch, (x, y) in enumerate(loader, 1):
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            if batch % 40 == 0:
                print(f"epoch {epoch} batch {batch}/{len(loader)} loss {total/(batch*args.batch):.3f} elapsed {time.time()-start:.0f}s", flush=True)
        synth_matrix, synth_f1 = evaluate(model, synth_loader, classes)
        real_matrix, real_f1 = evaluate(model, real_loader, classes)
        synth = summary(synth_matrix, synth_f1, classes, classes)
        real = summary(real_matrix, real_f1, classes, REAL_CLASSES)
        afid = None
        if afid_val_loader:
            afid_matrix, afid_f1 = evaluate(model, afid_val_loader, classes)
            afid = summary(afid_matrix, afid_f1, classes, ("defect_free",))
        score = (synth["macro_f1"] + real["macro_f1"] + (afid["accuracy"] if afid else 0)) / (3 if afid else 2)
        result = {"epoch": epoch, "train_loss": total / len(train), "synthetic_val": synth,
                  "real_val_available_classes": real, "afid_clean_val": afid, "selection_score": score}
        history.append(result)
        if score > best:
            best = score
            torch.save(model.state_dict(), args.out / "model.pt")
            (args.out / "best_epoch.txt").write_text(str(epoch))
        (args.out / "metrics.json").write_text(json.dumps({"scope": "real validation covers eight classes, several with fewer than five independent source photos; other eight classes synthetic-only", "history": history}, indent=2))
        print(f"epoch {epoch}: loss {result['train_loss']:.3f}; synthetic F1 {synth['macro_f1']:.3f}; real available-class F1 {real['macro_f1']:.3f}; AFID clean val {afid['accuracy'] if afid else 'n/a'}; {time.time()-start:.0f}s", flush=True)
    model.load_state_dict(torch.load(args.out / "model.pt", map_location="cpu", weights_only=True))
    test_matrix, test_f1 = evaluate(model, test_loader, classes)
    test = summary(test_matrix, test_f1, classes, REAL_CLASSES)
    (args.out / "real_test.json").write_text(json.dumps({"scope": "held-out real textile photos; eight labels, five with very small source counts; not target mill greige", "result": test}, indent=2))
    if afid_test_loader:
        afid_matrix, afid_f1 = evaluate(model, afid_test_loader, classes)
        afid_test_result = summary(afid_matrix, afid_f1, classes, ("defect_free",))
        (args.out / "afid_clean_test.json").write_text(json.dumps({"scope": "held-out AFID clean source group; 20 related crops from one photo series", "result": afid_test_result}, indent=2))
        print("AFID clean held-out source accuracy", round(afid_test_result["accuracy"], 3), flush=True)
    print("held-out real test", test["per_class_recall"], "macro-F1", round(test["macro_f1"], 3), flush=True)
    print("best epoch", (args.out / "best_epoch.txt").read_text(), "saved", args.out / "model.pt", flush=True)


if __name__ == "__main__":
    main()
