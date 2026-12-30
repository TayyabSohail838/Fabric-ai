"""Train the greige Hole and Neps logits with matched defects on mill textures."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

from prepare_hole_refresh import DATASET
from train_hole_refresh import RUN, archive, encode, export, metrics
from train_pinhole import ANNOTATIONS, PATCH, ROOT, marking, read_image, read_rows


def nep(texture, x, y, radius, rng):
    """A raised, fibrous clump with a soft cast shadow and loose fibre ends."""
    yy, xx = np.mgrid[:PATCH, :PATCH]
    angle = rng.uniform(0, 2 * np.pi)
    dx, dy = np.cos(angle), np.sin(angle)
    u = ((xx - x) * dx + (yy - y) * dy) / radius
    v = ((yy - y) * dx - (xx - x) * dy) / (radius * rng.uniform(.55, 1))
    shadow = np.exp(-((u - .65) ** 2 + v ** 2) * .9)
    result = texture * (1 - shadow[..., None] * rng.uniform(.18, .52))
    fuzz = rng.normal(0, .12, u.shape)
    mask = np.clip((1 + fuzz - np.hypot(u, v)) * radius + .4, 0, 1)
    tone = rng.uniform(-.33, .21) - .17 * u + fuzz
    tuft = np.clip(texture + tone[..., None], 0, 1)
    result += mask[..., None] * (tuft - result)
    for _ in range(int(rng.integers(3, 9))):
        points = np.array([x, y]) + rng.normal(size=(3, 2)) * radius * .86
        fibre = np.zeros((PATCH, PATCH), np.uint8)
        cv2.polylines(fibre, [np.rint(points * 16).astype(np.int32)], False, 255,
                      lineType=cv2.LINE_AA, shift=4)
        result += fibre[..., None] / 255 * rng.uniform(-.13, .20)
    return np.clip(result, 0, 1).astype(np.float32)


def generate(out):
    rows = read_rows(ANNOTATIONS)
    for key in ("source", "group"):
        splits = {}
        for row in rows:
            if splits.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"Mixed splits for {row[key]}")
    dataset = {}
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "source", "path", "label", "x", "y", "radius"])
        for split, count, seed in (("train", 640, 3012), ("val", 100, 3013), ("test", 160, 3014)):
            rng = np.random.default_rng(seed)
            sources = [r for r in rows if r["split"] == split and r["label"] == "defect_free"]
            examples = dataset[split] = []
            for label in ("hole", "neps", "defect_free"):
                (out / split / label).mkdir(parents=True)
            for i in range(count):
                row = sources[i % len(sources)]
                image = read_image(ROOT / "tmp/holes_drive" / (row["source"] + ".jpg"))
                h, w = image.shape[:2]
                side = round(min(w, h) * rng.uniform(.09, .23))
                left = int(np.clip(w * float(row["x"]) - side / 2, 0, w - side))
                top = int(np.clip(h * float(row["y"]) - side / 2, 0, h - side))
                base = cv2.resize(image[top:top + side, left:left + side], (224, 224))
                base = np.rot90(base, i % 4).astype(np.float32) / 255
                base *= rng.uniform(.74, 1.12) * rng.uniform(.9, 1.1, 3)
                x, y = rng.integers(24, 200, 2)
                radius = np.exp(rng.uniform(np.log(1.25), np.log(7)))
                blur = rng.uniform(.32, .92)
                quality = int(rng.integers(65, 96))
                noise = rng.normal(0, .007, base.shape).astype(np.float32)
                for label in ("hole", "neps", "defect_free"):
                    view = base.copy()
                    tile = view[y-24:y+24, x-24:x+24]
                    if label == "hole":
                        tile[:] = marking(tile, 24, 24, radius, label, rng)
                    elif label == "neps":
                        tile[:] = nep(tile, 24, 24, radius, rng)
                    pixels = cv2.GaussianBlur(view, (0, 0), blur) + noise
                    path = out / split / label / f"{i:04}.jpg"
                    rgb = np.uint8(np.clip(pixels, 0, 1) * 255 + .5)
                    if not cv2.imwrite(str(path), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality]):
                        raise OSError(path)
                    writer.writerow([split, row["source"], path.relative_to(out), label, x, y, radius])
                    examples.append((path, label))
            print(split, len(examples), "synthetic views", flush=True)
    return dataset


def train(out):
    out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(3012)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    labels = json.loads((RUN / "greige/metrics.json").read_text())["labels"]
    focus = [labels.index(name) for name in ("hole", "neps")]
    model = mobilenet_v3_small(weights=None, num_classes=len(labels))
    model.load_state_dict(torch.load(RUN / "greige/model.pt", weights_only=True, map_location="cpu"))
    model.eval().requires_grad_(False)
    head = model.classifier[3]
    synthetic = generate(out)
    old = archive(True, labels)
    fresh = read_rows(DATASET / "manifest.csv")
    recent = [(DATASET / row["path"], row["label"]) for row in fresh if row["split"] == "train"]
    replay = recent + old["train"]
    samples = synthetic["train"] + replay
    features, truth = encode(model, samples, labels)
    print("Encoded", len(samples), "training images", flush=True)
    original = head(features)
    scale = torch.tensor([1.] * len(synthetic["train"]) + [3.] * len(recent) + [2.] * len(old["train"]))
    scale[(truth == focus[1]) & (torch.arange(len(samples)) >= len(synthetic["train"]))] = 6.
    delta = nn.Linear(head.in_features, 2)
    nn.init.zeros_(delta.weight)
    nn.init.zeros_(delta.bias)
    optimizer = torch.optim.AdamW(delta.parameters(), lr=.002)

    def evaluate(split):
        groups = {"matched": synthetic[split], "archive": old[split]}
        for view in ("full", "detail", "wide", "control"):
            groups[view] = [(DATASET / r["path"], r["label"]) for r in fresh
                            if r["split"] == split and r["view"] == view]
        if split == "val":
            groups["prior_synthetic"] = old["synthetic_val"]
        return {k: encode(model, v, labels) for k, v in groups.items()}

    @torch.no_grad()
    def scores(parts, adjusted):
        result = {}
        for key, (x, y) in parts.items():
            logits = head(x)
            if adjusted:
                logits[:, focus] += delta(x)
            result[key] = metrics(logits, y, labels)
        return result

    val = evaluate("val")
    baseline = scores(val, False)
    best, weights = None, None
    for epoch in range(1, 31):
        for batch in torch.randperm(len(samples)).split(64):
            change = delta(features[batch])
            logits = original[batch].clone()
            logits[:, focus] += change
            loss = nn.functional.cross_entropy(logits, truth[batch], reduction="none")
            anchor = (batch >= len(synthetic["train"])).float()
            loss = (loss * scale[batch] + .055 * anchor * change.square().mean(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        now = scores(val, True)
        valid = all(now[k]["correct"] >= baseline[k]["correct"] - 2
                    for k in ("archive", "prior_synthetic"))
        valid &= now["control"]["false_holes"] <= baseline["control"]["false_holes"]
        valid &= now["archive"]["by_label"]["neps"].get("neps", 0) >= 3
        real = sum(now[k]["correct"] for k in ("detail", "wide", "full", "control"))
        rank = (valid, now["matched"]["correct"] + 6 * real, now["archive"]["correct"])
        if best is None or rank > best:
            best, chosen = rank, epoch
            weights = {key: value.clone() for key, value in delta.state_dict().items()}
    delta.load_state_dict(weights)
    test = evaluate("test")
    report = dict(epoch=chosen, validation_guard=best[0], train=len(samples),
                  validation=dict(old=baseline, new=scores(val, True)),
                  test=dict(old=scores(test, False), new=scores(test, True)))
    with torch.no_grad():
        head.weight[focus] += delta.weight
        head.bias[focus] += delta.bias
    torch.save(model.state_dict(), out / "model.pt")
    report["onnx_max_error"] = export(model, out / "model.onnx", len(labels))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print("selected", chosen, best)
    for split in ("validation", "test"):
        for version, result in report[split].items():
            print(split, version, {k: v["correct"] for k, v in result.items()}, result["matched"]["by_label"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/neps_holes")
    train(parser.parse_args().out)
