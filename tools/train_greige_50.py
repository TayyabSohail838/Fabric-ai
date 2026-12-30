"""Fine-tune the greige classification head, keeping IMG_7289 training-only."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small
from torchvision import transforms as T

from train_greige_mixed import (ROOT, REAL_CLASSES, Images, evaluate, real_items,
                                summary, synthetic_items)

DATA = ROOT / "data"
BASE = ROOT / "experiments/greige_15_afid_continued"
LABELS = json.loads((BASE / "classes.json").read_text())
TRANSFORM = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                       T.Normalize([.485, .456, .406], [.229, .224, .225])])


def clip_items(name, expected):
    folder = (DATA / name).resolve()
    with (folder / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if Counter(r["label"] for r in rows) != Counter(expected):
        raise ValueError(f"Unexpected counts in {folder}")
    items = []
    for row in rows:
        path = folder / row["path"]
        if (path.resolve().parent != folder / "train" / row["label"]
                or row["source_group"] != "IMG_7289_one_clip_train_only"):
            raise ValueError(path)
        if "sha256" in row and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Modified sample {path}")
        items.append((path, row["label"]))
    if len(set(items)) != len(items):
        raise ValueError("Repeated clip sample")
    return items


def afid(split):
    items = [(p, "defect_free") for p in sorted(
        (DATA / "greige_afid_split" / split / "defect_free").glob("*.jpg"))]
    if not items:
        raise ValueError(f"Missing AFID {split}")
    return items


@torch.no_grad()
def features(model, samples):
    xs, ys = [], []
    for batch, (x, y) in enumerate(DataLoader(Images(samples, LABELS, TRANSFORM), batch_size=32), 1):
        xs.append(model.avgpool(model.features(x)).flatten(1))
        ys.append(y)
        if batch % 25 == 0:
            print("Encoded", batch * 32, "of", len(samples), flush=True)
    return torch.cat(xs), torch.cat(ys)


def metrics(head, data, scope):
    matrix, f1 = evaluate(head, [data], LABELS)
    return summary(matrix, f1, LABELS, scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/greige_15_img7289_50")
    parser.add_argument("--preserve", action="store_true",
                        help="Distill original scores on non-clip training data to reduce forgetting")
    args = parser.parse_args()
    torch.manual_seed(728950)
    torch.set_num_threads(4)
    synth, synth_val = synthetic_items(DATA / "synthetic_greige_15")
    new = clip_items("synthetic_img7289_50", dict.fromkeys(LABELS[1:], 50))
    old = clip_items("synthetic_img7289", dict.fromkeys(LABELS, 24))
    real = real_items("train")
    clean = afid("train")
    train = new + old + synth + real + clean
    val = real_items("val", exclude_overlapping=True)
    if len(val) != 404 or len(new) != 750:
        raise ValueError("Check training and filtered validation inputs")
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(LABELS))
    model.load_state_dict(torch.load(BASE / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    model.features.requires_grad_(False)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "classes.json").write_text(json.dumps(LABELS, indent=2))
    counts = {"new": len(new), "prior_clip": len(old), "synthetic": len(synth),
              "real": len(real), "afid": len(clean), "total": len(train),
              "per_class": dict(Counter(c for _, c in train))}
    print("Training inputs", counts, flush=True)
    x, y = features(model, train)
    validation = features(model, val)
    synthetic = features(model, synth_val)
    control = features(model, afid("val"))
    # Every image is used once each epoch. Balance classes without replacement.
    weight = torch.tensor([1.] * (len(new)+len(old)+len(synth)) +
                          [3.] * len(real) + [8.] * len(clean))
    clip_size = len(new) + len(old)
    weight[:clip_size][y[:clip_size] == 0] *= 6
    weight /= torch.bincount(y, weights=weight)[y]
    weight /= weight.mean()
    head = model.classifier
    with torch.no_grad():
        teacher = head(x)
    archive = torch.arange(len(y)) >= clip_size
    if args.preserve:
        # Keep the same dropout-free behavior as inference for score matching.
        # Anchor the existing archive predictions, with no teacher on the new domain.
        weight[archive] *= .12
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.00004, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    history = []
    best = None
    for epoch in range(9):
        if epoch:
            head.train(not args.preserve)
            for ids in torch.randperm(len(y)).split(64):
                optimizer.zero_grad()
                logits = head(x[ids])
                loss = (loss_fn(logits, y[ids]) * weight[ids]).mean()
                if args.preserve:
                    drift = (logits - teacher[ids]).square().mean(dim=1)
                    loss = loss + (drift * archive[ids]).mean()
                loss.backward()
                optimizer.step()
        head.eval()
        a = metrics(head, validation, REAL_CLASSES)
        b = metrics(head, synthetic, LABELS)
        c = metrics(head, control, ("defect_free",))
        fit = metrics(head, (x[:len(new)], y[:len(new)]), LABELS[1:])
        history.append(dict(epoch=epoch, archive_val=a, synthetic_val=b, afid_val=c,
                            new_training_fit=fit))
        print(epoch, "archive val acc/F1, synthetic val F1, AFID val, new train fit",
              *[round(v, 4) for v in (a["accuracy"], a["macro_f1"], b["macro_f1"],
                                       c["accuracy"], fit["accuracy"])], flush=True)
        # Select by validation only. Prefer preserving existing real-photo results.
        if epoch == 0:
            baseline = a, b, c
            continue
        eligible = (a["accuracy"] >= baseline[0]["accuracy"] and
                    a["macro_f1"] >= baseline[0]["macro_f1"] and
                    b["macro_f1"] >= baseline[1]["macro_f1"] - .01 and
                    c["accuracy"] >= baseline[2]["accuracy"])
        score = (eligible, a["macro_f1"] + a["accuracy"] + b["macro_f1"] + c["accuracy"])
        if best is None or score > best:
            best, selected = score, epoch
            torch.save(model.state_dict(), args.out / "model.pt")
    report = dict(training=counts, preserve=args.preserve, selected_epoch=selected, matched_validation=best[0],
                  history=history)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print("Selected", selected, "matched validation", best[0], flush=True)
    test = features(model, real_items("test", exclude_overlapping=True))
    afid_test = features(model, afid("test"))
    for folder in [BASE, args.out]:
        model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        result = metrics(head, test, REAL_CLASSES)
        report[folder.name] = dict(archive_test=result,
                                   afid_test=metrics(head, afid_test, ("defect_free",)))
        print(folder.name, result["total"], result["accuracy"], result["macro_f1"], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
