"""Classify high-resolution pinhole proposals as openings, neps or background."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from compare_pinhole import open_model
from train_neps import nep
from train_multi_holes import OUT as MULTI, DATASET, render
from train_pinhole import (ANNOTATIONS, CAMERAS, LIGHTS, PATCH, ROOT, capture_pair,
                           marking, read_image, read_rows, tensor)

RAW = ROOT / "tmp/holes_drive"
OUT = ROOT / "experiments/spot_review"
LABELS = ["background", "hole", "neps"]


class SpotReview(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv2d(2, 12, 5, stride=2, padding=2), nn.BatchNorm2d(12), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(.18), nn.Linear(32 * 9, 3))

    def forward(self, image):
        grey = image[:, :1] * .299 + image[:, 1:2] * .587 + image[:, 2:3] * .114
        centered = grey - grey.mean(dim=(2, 3), keepdim=True)
        return self.classifier(torch.cat((centered * 6, grey), dim=1))


def patch(image, x, y, side):
    size = max(2, min(round(side), *image.shape[:2]))
    top = round(np.clip(y - size / 2, 0, image.shape[0] - size))
    left = round(np.clip(x - size / 2, 0, image.shape[1] - size))
    return cv2.resize(image[top:top+size, left:left+size], (PATCH, PATCH), interpolation=cv2.INTER_AREA)


def mill_boxes(split):
    boxes = {r["id"]: r for r in read_rows(ANNOTATIONS.with_name("yolo_review_boxes.csv"))}
    result = {}
    points = [r for r in read_rows(ANNOTATIONS) if r["split"] == split and r["label"] == "hole"]
    if split == "test":
        points.extend(dict(source=r["source"], x=r["hole_x"], y=r["hole_y"])
                      for r in read_rows(ANNOTATIONS.with_name("sqa_frames.csv")))
    for i, row in enumerate(points):
        box = boxes.get(f"{split}{i}")
        if not box:
            continue
        source = row["source"]
        if source not in result:
            from PIL import Image
            with Image.open(RAW / (source + ".jpg")) as im:
                result[source] = (im.size, [])
        (w, h), regions = result[source]
        side = round(min(h, w) * .12)
        left = round(np.clip(float(row["x"]) * w - side / 2, 0, w - side))
        top = round(np.clip(float(row["y"]) * h - side / 2, 0, h - side))
        x0, y0, x1, y1 = [float(box[key]) * side / 200 for key in ("x0", "y0", "x1", "y1")]
        regions.append((left + (x0+x1)/2, top + (y0+y1)/2, max(x1-x0, y1-y0)))
    return result


def simulate(rows, split, pairs, rng):
    sources = [r for r in rows if r["split"] == split and r["label"] == "defect_free"]
    textures = []
    for r in sources:
        image = read_image(RAW / (r["source"] + ".jpg"))
        h, w = image.shape[:2]
        x, y = int(float(r["x"])*w), int(float(r["y"])*h)
        half = round(min(w, h)*.11)
        textures.append(image[y-half:y+half, x-half:x+half].copy())
    cameras = list(CAMERAS)[:-1] if split != "test" else ["unseen_soft"]
    for i in range(pairs):
        j = i % len(sources)
        base = textures[j]
        side = min(len(base), max(48, int(len(base) * rng.uniform(.22, .82))))
        top, left = rng.integers(0, len(base)-side+1, 2)
        tile = cv2.resize(base[top:top+side, left:left+side], (PATCH, PATCH), interpolation=cv2.INTER_AREA)
        texture = np.rot90(tile, i % 4).astype(np.float32) / 255
        x, y = rng.uniform(19, 29, 2)
        radius = np.exp(rng.uniform(np.log(1.3), np.log(8)))
        hole = marking(texture, x, y, radius, "hole", rng)
        tuft = nep(texture, x, y, radius, rng)
        light, camera = rng.choice(list(LIGHTS)), rng.choice(cameras)
        a, b = capture_pair(hole, tuft, light, camera, rng)
        yield a, 1, "synthetic"
        yield b, 2, "synthetic"
        if i % 2 == 0:
            kind = rng.choice(["clean", "speck", "smudge", "fibre"])
            other = marking(texture, x, y, radius, kind, rng)
            yield capture_pair(other, other, light, camera, rng)[0], 0, "synthetic"


def real_patches(split, rng):
    repeats = 35 if split == "train" else 1
    for source, (_, boxes) in mill_boxes(split).items():
        image = read_image(RAW / (source + ".jpg"))
        for x, y, size in boxes:
            for _ in range(repeats):
                side = size * rng.uniform(3.2, 9) if repeats > 1 else max(image.shape) * PATCH / 768
                dx, dy = rng.uniform(-.12, .12, 2) * side if repeats > 1 else (0, 0)
                yield patch(image, x+dx, y+dy, side), 1, "mill"
    for path in sorted((ROOT / "data/greige_real_extra" / split / "neps").glob("*.jpg")):
        image = read_image(path)
        h, w = image.shape[:2]
        for _ in range(repeats):
            side = min(h, w) * (rng.uniform(.65, 1) if repeats > 1 else 1)
            yield patch(image, w/2, h/2, side), 2, "archive"
    for r in read_rows(ANNOTATIONS):
        if r["split"] != split or r["label"] != "defect_free":
            continue
        image = read_image(RAW / (r["source"] + ".jpg"))
        h, w = image.shape[:2]
        for _ in range(repeats):
            dx, dy = rng.uniform(-.055, .055, 2) if repeats > 1 else (0, 0)
            yield patch(image, (float(r["x"])+dx)*w, (float(r["y"])+dy)*h,
                        min(h,w)*rng.uniform(.06, .13)), 0, "mill"
    for row in json.loads((MULTI / "manifest.json").read_text()):
        if row["split"] != split or not Path(row["image"]).name.startswith("garment_"):
            continue
        image = read_image(MULTI / row["image"])
        for x0, y0, x1, y1 in row["boxes"]:
            yield patch(image, (x0+x1)*320, (y0+y1)*320, 640*max(x1-x0, y1-y0)*3), 1, "garment"


def hard_examples(rng):
    """Mine false peaks exclusively on labeled training textures and frames."""
    detector = open_model(ROOT / "static/pinhole_camera.onnx")
    for row in json.loads((MULTI / "manifest.json").read_text()):
        if row["split"] != "train" or not Path(row["image"]).name.startswith("multi_"):
            continue
        image = read_image(MULTI / row["image"])
        heat = detector.run(None, {"image":tensor(image[None]).numpy()})[0][0,0]
        region = heat[8:-8,8:-8]
        for _ in range(12):
            _, score, _, (col, line) = cv2.minMaxLoc(region)
            if score < .4:
                break
            region[max(0,line-9):line+10,max(0,col-9):col+10] = -100
            x,y = col+8, line+8
            # Distractor tufts and weave are both non-openings. Ignore ambiguous edges.
            distances = [np.hypot(max(a*416-x,0,x-c*416), max(b*416-y,0,y-d*416))
                         for a,b,c,d in row["boxes"]]
            distance = min(distances, default=100)
            if distance < 2 or distance > 20:
                yield patch(image,x,y,PATCH), int(distance < 2), "training_peaks"
    sources = sorted((ROOT / "data/train/defect_free").glob("*.jpg"))
    for path in [p for p in sources if not p.name.startswith("synth")][:500]:
        base = cv2.resize(read_image(path), (PATCH,PATCH), interpolation=cv2.INTER_AREA)
        texture = base.astype(np.float32) / 255
        x,y = rng.uniform(19,29,2)
        radius = rng.uniform(1.6,6)
        hole = marking(texture,x,y,radius,"hole",rng)
        tuft = nep(texture,x,y,radius,rng)
        a,b = capture_pair(hole,tuft,rng.choice(list(LIGHTS)),"compressed",rng)
        yield a,1,"archive_synthetic"
        yield b,2,"archive_synthetic"
        yield base,0,"archive_synthetic"


def scale_examples(rng):
    """Match a small YOLO box with its immediate surrounding weave."""
    sources = sorted((DATASET / "images/train").glob("clean_*.jpg"))
    for i in range(800):
        tufts = []
        image, boxes = render(read_image(sources[i%len(sources)]), 3, rng, i%2 == 0, tufts)
        for a,b,c,d in boxes:
            x, y = 208*(a+c), 208*(b+d)
            side = 416 * max(c-a,d-b) * rng.uniform(3,5)
            dx,dy = rng.uniform(-.05,.05,2)*side
            yield patch(image,x+dx,y+dy,max(32,side)),1,"multi_synthetic"
        for x,y,r in tufts:
            dx,dy = rng.uniform(-.45,.45,2)*r
            yield patch(image,x+dx,y+dy,max(32,r*rng.uniform(5,10))),2,"multi_synthetic"


def examples(split, pairs, seed, refine=False):
    rng = np.random.default_rng(seed)
    records = list(simulate(read_rows(ANNOTATIONS), split, pairs, rng))
    records.extend(real_patches(split, rng))
    if refine:
        if refine == "scales":
            records.extend(scale_examples(rng))
        else:
            records.extend(hard_examples(rng))
    images, labels, origins = zip(*records)
    print(split, Counter(origins), Counter(labels), flush=True)
    return torch.tensor(np.stack(images)), torch.tensor(labels), np.array(origins)


@torch.no_grad()
def evaluate(model, data):
    images, labels, origins = data
    model.eval()
    predicted = torch.cat([model(batch.permute(0,3,1,2).float() / 255) for batch in images.split(128)]).argmax(1)
    report = {}
    for origin in sorted(set(origins)):
        mask = origins == origin
        matrix = torch.bincount(labels[mask] * 3 + predicted[mask], minlength=9).reshape(3,3)
        report[str(origin)] = matrix.tolist()
    return report


def train(out, pairs, epochs, seed, init, scales):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    images, labels, origins = examples("train", pairs, seed, "scales" if scales else init is not None)
    validation = examples("val", 300, 3213)
    model = SpotReview()
    if init:
        model.load_state_dict(torch.load(init, weights_only=True, map_location="cpu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008 if init else .002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    best = -1
    for epoch in range(1, epochs+1):
        model.train()
        for batch in torch.randperm(len(images)).split(96):
            x = images[batch].permute(0,3,1,2).float() / 255
            if torch.rand(()) < .5:
                x = x.flip(3)
            if torch.rand(()) < .5:
                x = x.flip(2)
            logits = model(x)
            losses = nn.functional.cross_entropy(logits, labels[batch], reduction="none")
            # Unlabeled peaks provide evidence against holes but may also be neps.
            other = torch.from_numpy(origins[batch.numpy()] == "training_peaks") & (labels[batch] == 0)
            negative = logits.logsumexp(1) - logits[:, [0,2]].logsumexp(1)
            loss = torch.where(other, negative, losses).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        results = evaluate(model, validation)
        matrix = np.array(results["synthetic"])
        accuracy = matrix.trace() / matrix.sum()
        score = accuracy + .25 * np.trace(results["mill"]) / np.sum(results["mill"])
        score += .05 * results["archive"][2][2] / max(1, np.sum(results["archive"]))
        print(epoch, round(accuracy, 4), results["mill"], results["archive"], flush=True)
        if score > best:
            best, selected, val = score, epoch, results
            torch.save(model.state_dict(), out / "model.pt")
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    model.eval()
    test = evaluate(model, examples("test", 500, 3214))
    path = out / "review.onnx"
    torch.onnx.export(model, (torch.zeros(1,3,48,48),), str(path), input_names=["image"],
                      output_names=["scores"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {0: "batch"}, "scores": {0: "batch"}})
    probe = tensor(images[:12].numpy())
    output = open_model(path).run(None, {"image": probe.numpy()})[0]
    np.testing.assert_allclose(output, model(probe).detach().numpy(), atol=5e-5, rtol=1e-5)
    report = dict(labels=LABELS, epoch=selected, training=Counter(origins.tolist()),
                  seed=seed, validation=val, test=test)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pairs", type=int, default=3200)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=3312)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--scales", action="store_true")
    args = parser.parse_args()
    train(args.out, args.pairs, args.epochs, args.seed, args.init, args.scales)
