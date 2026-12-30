"""Fine-tune and evaluate the existing fabric inspection classifiers on holes."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import onnxruntime as ort
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small

from prepare_hole_refresh import DATASET
from train_greige_50 import TRANSFORM
from train_greige_mixed import Images, ROOT, real_items, synthetic_items

DATA = ROOT / "data"
GREIGE = ROOT / "experiments/greige_15_afid_continued"
MAIN_LABELS = ["defect_free", "hole", "horizontal", "lines", "stain", "verticle"]
RUN = ROOT / "experiments/holes_2026-12-29"


def select(items, limit, seed):
    result = []
    for label in sorted({label for _, label in items}):
        paths = sorted(path for path, name in items if name == label)
        rng = torch.Generator().manual_seed(seed)
        result.extend((paths[i], label) for i in torch.randperm(len(paths), generator=rng)[:limit])
    return result


def pixel_key(path):
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        return image.size, hashlib.sha256(image.tobytes()).digest()


def archive(greige, labels):
    with (DATA / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        original = list(csv.DictReader(stream))
    archive_groups = {DATA / row["split"] / row["file"]: row["group"] for row in original}
    if greige:
        extra = DATA / "greige_real_extra"
        with (extra / "manifest.csv").open(newline="", encoding="utf-8") as stream:
            archive_groups.update({extra / row["path"]: row["group"]
                                   for row in csv.DictReader(stream)})
        parts = {split: real_items(split) for split in ("train", "val", "test")}
    else:
        parts = {}
        for split in ("train", "val", "test"):
            present = {path for label in labels for path in (DATA / split / label).glob("*.jpg")}
            parts[split] = [(DATA / split / row["file"], row["class"]) for row in original
                            if row["split"] == split and DATA / split / row["file"] in present]
    train_groups = {archive_groups[path] for path, _ in parts["train"]}
    used = {pixel_key(path) for path, _ in parts["train"]}
    for split in ("val", "test"):
        unique = []
        for path, label in parts[split]:
            if archive_groups[path] in train_groups:
                continue
            key = pixel_key(path)
            if key not in used:
                unique.append((path, label))
                used.add(key)
        parts[split] = unique
    parts["train"] = select(parts["train"], 150, 1229)
    if greige:
        train, val = synthetic_items(DATA / "synthetic_greige_15")
        parts["train"] += select(train, 36, 1229)
        parts["synthetic_val"] = select(val, 35, 1230)
    return parts


@torch.no_grad()
def encode(model, items, labels):
    vectors, truths = [], []
    for batch, y in DataLoader(Images(items, labels, TRANSFORM), batch_size=32):
        features = model.avgpool(model.features(batch)).flatten(1)
        vectors.append(model.classifier[:3](features))
        truths.append(y)
    return torch.cat(vectors), torch.cat(truths)


def metrics(logits, y, labels):
    predictions = logits.argmax(1)
    counts = torch.bincount(y * len(labels) + predictions, minlength=len(labels) ** 2)
    matrix = counts.reshape(len(labels), len(labels))
    present = set(y.tolist())
    hole = labels.index("hole")
    return dict(total=len(y), correct=int((predictions == y).sum()),
                hole_count=int((y == hole).sum()), hole_correct=int(matrix[hole, hole]),
                false_holes=int(matrix[:, hole].sum() - matrix[hole, hole]),
                by_label={name: {labels[j]: int(count) for j, count in enumerate(matrix[i]) if count}
                          for i, name in enumerate(labels) if i in present})


def export(model, out, count):
    sample = torch.randn(1, 3, 224, 224)
    model.eval()
    torch.onnx.export(model, (sample,), str(out), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(out), opts, providers=["CPUExecutionProvider"])
    probe = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        expected = model(probe)
    actual = torch.from_numpy(session.run(["logits"], {"input": probe.numpy()})[0])
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=1e-5)
    if actual.shape != (4, count):
        raise ValueError(f"Unexpected output shape {actual.shape}")
    return float((actual - expected).abs().max())


def train(dataset, out, greige, init=None, focus_confusions=False):
    torch.manual_seed(1229)
    torch.set_num_threads(4)
    labels = json.loads((GREIGE / "classes.json").read_text()) if greige else MAIN_LABELS
    weights = init or (GREIGE / "model.pt" if greige else ROOT / "fabric_model.pt")
    aliases = {} if greige else {"oil_stain": "stain", "weft_bar": "horizontal"}
    hole = labels.index("hole")
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(labels))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    output = model.classifier[3]

    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    def items(rows):
        return [(dataset / r["path"], aliases.get(r["label"], r["label"])) for r in rows]

    old = archive(greige, labels)
    fresh = [r for r in rows if r["split"] == "train"]
    parts = {"archive_val": old["val"], "archive_test": old["test"]}
    if greige:
        parts["archive_synthetic_val"] = old["synthetic_val"]
    for split in ("val", "test"):
        for scope in ("roi", "full"):
            parts[f"new_{split}_{scope}"] = items(
                [r for r in rows if r["split"] == split and (r["view"] == "full") == (scope == "full")]
            )
    optimization = items(fresh) + old["train"]
    print(out.name, "training", Counter(label for _, label in optimization), flush=True)
    features, truth = encode(model, optimization, labels)
    base = output(features)
    print(out.name, "encoded training data", flush=True)
    fit = {key: encode(model, samples, labels) for key, samples in parts.items() if "test" not in key}
    delta = nn.Linear(features.shape[1], 1)
    nn.init.zeros_(delta.weight)
    nn.init.zeros_(delta.bias)

    def adjust(x, logits):
        adjusted = logits.clone()
        adjusted[:, hole] += delta(x).flatten()
        return adjusted

    def report(data):
        with torch.no_grad():
            return {key: metrics(adjust(x, output(x)), y, labels) for key, (x, y) in data.items()}

    def fraction(row):
        return row["correct"] / row["total"]

    baseline = report(fit)
    old_val = baseline["archive_val"]
    old_mask = torch.arange(len(truth)) >= len(fresh)
    factors = torch.tensor([1.65 if r["view"] == "synthetic_hard" else
                            1.3 if r["view"] == "synthetic" else 5.0 for r in fresh]
                           + [1.4] * len(old["train"]))
    non_hole_logits = torch.cat((base[:, :hole], base[:, hole+1:]), dim=1).logsumexp(1)
    margin = base[:, hole] - non_hole_logits
    target = (truth == hole).float()
    if focus_confusions:
        # Mine training-only misses near the decision boundary. Very low-margin
        # positives can have a subpixel hole and should not dominate the fit.
        top = base.argmax(1)
        confusion = (target.bool() != (top == hole)) & (margin.abs() < 8)
        recent = ~old_mask
        factors[recent & confusion] *= 2.5
        factors[old_mask & confusion] *= 1.5
        factors[torch.tensor([r["view"] == "synthetic_hard" for r in fresh] +
                             [False] * len(old["train"]))] *= .75
        print(out.name, "mined training confusions", int(confusion.sum()), flush=True)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.AdamW(delta.parameters(), lr=.001 if focus_confusions else .002,
                                  weight_decay=.01)
    history, best_score, best_weights = [], None, None
    for epoch in range(1, 31):
        for index in torch.randperm(len(truth)).split(64):
            optimizer.zero_grad()
            correction = delta(features[index]).flatten()
            loss = (criterion(margin[index] + correction, target[index]) * factors[index]).mean()
            loss += .065 * (correction.square() * old_mask[index]).mean()
            if focus_confusions:
                # Preserve well-classified controls with a larger penalty for
                # upward shifts of their Hole score.
                stable_negative = (target[index] == 0) & (margin[index] < -2)
                loss += .20 * (correction.relu().square() * stable_negative).mean()
            loss.backward()
            optimizer.step()
        scores = report(fit)
        history.append(scores)
        control = scores["archive_val"]
        roi, full = scores["new_val_roi"], scores["new_val_full"]
        eligible = (fraction(control) >= fraction(old_val) - .025 and
                    control["false_holes"] <= old_val["false_holes"] + max(2, round(.012 * old_val["total"])))
        if greige:
            eligible &= fraction(scores["archive_synthetic_val"]) >= fraction(baseline["archive_synthetic_val"]) - .025
        score = (eligible, .43 * fraction(roi) + .24 * fraction(full) + .33 * fraction(control))
        if best_score is None or score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = {key: value.detach().clone() for key, value in delta.state_dict().items()}

    delta.load_state_dict(best_weights)
    test = {key: encode(model, samples, labels) for key, samples in parts.items() if "test" in key}
    baseline.update({key: metrics(output(x), y, labels) for key, (x, y) in test.items()})
    result = report({**fit, **test})
    out.mkdir(exist_ok=False, parents=True)
    with torch.no_grad():
        output.weight[hole].add_(delta.weight[0])
        output.bias[hole].add_(delta.bias[0])
    torch.save(model.state_dict(), out / "model.pt")
    report_payload = dict(labels=labels, base_weights=str(weights.resolve().relative_to(ROOT)
                                                          if weights.resolve().is_relative_to(ROOT)
                                                          else weights.resolve()),
                          training_count=len(optimization), archive_replay=len(old["train"]),
                          new_training_views=dict(Counter(r["view"] for r in fresh)),
                          focus_confusions=focus_confusions,
                          epoch=best_epoch, validation_guard=best_score[0], baseline=baseline,
                          candidate=result, history=history)
    (out / "metrics.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    report_payload["onnx_max_abs_logit_error"] = export(model, out / "model.onnx", len(labels))
    (out / "metrics.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(out.name, "epoch", best_epoch, "validation guard", best_score[0], flush=True)
    for key in result:
        print(key, baseline[key]["by_label"], "->", result[key]["by_label"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--model", choices=("main", "greige"), required=True)
    parser.add_argument("--init", type=Path, help="Override the starting checkpoint")
    parser.add_argument("--focus-confusions", action="store_true",
                        help="Emphasize training errors near the Hole decision boundary")
    args = parser.parse_args()
    train(args.dataset, args.out / args.model, args.model == "greige", args.init, args.focus_confusions)
