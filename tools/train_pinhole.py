"""Train and audit a high-resolution heatmap detector for small fabric openings."""
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from prepare_hole_refresh import ANNOTATIONS
from train_greige_mixed import ROOT


PATCH = 48
LONG_EDGE = 768
BORDER = 8
LIGHTS = {
    "neutral": (1.0, (1, 1, 1), .09),
    "warm": (.94, (1.08, 1, .84), .15),
    "cool": (.96, (.84, .98, 1.10), .14),
    "low_light": (.55, (1, .98, .91), .20),
    "side_light": (.87, (1.02, 1, .97), .38),
    "bright": (1.28, (1, 1, 1), .17),
}
# Blur sigma, sensor noise, intermediate sampling ratio, and JPEG quality.
CAMERAS = {
    "sharp_phone": ((.15, .45), (.002, .009), (.9, 1), (82, 97)),
    "webcam": ((.45, .95), (.007, .023), (.73, 1), (56, 83)),
    "usb_scope": ((.30, .80), (.004, .016), (.8, 1), (68, 91)),
    "compressed": ((.55, 1.15), (.008, .023), (.66, .91), (40, 72)),
    "unseen_soft": ((.75, 1.30), (.009, .027), (.67, .94), (46, 76)),
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_image(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def jpg(pixels, quality):
    with io.BytesIO() as stream:
        Image.fromarray(pixels).save(stream, format="JPEG", quality=quality)
        return np.array(Image.open(stream))


def sample_texture(image, row, rng):
    h, w = image.shape[:2]
    side = max(PATCH, round(min(w, h) * rng.uniform(.062, .125)))
    cx, cy = float(row["x"]) * w, float(row["y"]) * h
    dx, dy = rng.uniform(-.25, .25, 2) * side
    x = int(np.clip(cx + dx - side / 2, 0, w - side))
    y = int(np.clip(cy + dy - side / 2, 0, h - side))
    tile = image[y:y + side, x:x + side]
    return np.rot90(cv2.resize(tile, (PATCH, PATCH), interpolation=cv2.INTER_AREA),
                    int(rng.integers(4))).astype(np.float32) / 255


def marking(texture, x, y, radius, kind, rng):
    """Render at subpixel coordinates and preserve weave texture in surface marks."""
    yy, xx = np.mgrid[:PATCH, :PATCH].astype(np.float32)
    angle = rng.uniform(0, np.pi)
    dx, dy = xx - x, yy - y
    u = (dx * np.cos(angle) + dy * np.sin(angle)) / radius
    v = (dy * np.cos(angle) - dx * np.sin(angle)) / radius
    aspect = rng.uniform(.48, 1)
    if kind == "hole":
        v /= aspect
        theta = np.arctan2(v, u)
        rough = 1 + .13 * np.sin(3 * theta + angle) + .08 * np.sin(5 * theta - angle)
        distance = np.hypot(u, v) / rough
        core = np.clip((1 - distance) * radius + .5, 0, 1)[..., None]
        rim = np.exp(-((distance - 1) * radius / .8) ** 2) * np.clip(.55 + u * .55, 0, 1)
        cloth = np.clip(texture + rim[..., None] * rng.uniform(.018, .14), 0, 1)
        # A dark backing and a brighter transmitted-light opening are both possible.
        center = texture[int(y), int(x)]
        backing = center * rng.uniform(.12, .76)
        if rng.random() < .12:
            backing = np.minimum(1, center + rng.uniform(.10, .40))
        return cloth * (1 - core) + backing * core
    if kind == "clean":
        return texture
    if kind == "fibre":
        aspect *= .26
    distance = u ** 2 + (v / aspect) ** 2
    fade = np.exp(-distance * rng.uniform(.55, 1.15))[..., None]
    strength = rng.uniform(.025, .30)
    tint = rng.uniform(.65, 1.3, 3) if kind == "speck" else 1
    return texture * (1 - fade * strength * tint)


def capture_pair(positive, negative, light, camera, rng):
    exposure, balance, gradient = LIGHTS[light]
    blur, noise, samples, quality = CAMERAS[camera]
    yy, xx = np.mgrid[-1:1:complex(PATCH), -1:1:complex(PATCH)]
    angle = rng.uniform(0, 2 * np.pi)
    shading = ((1 + gradient * (xx * np.cos(angle) + yy * np.sin(angle)))
               * exposure * rng.uniform(.88, 1.10))
    gain = (shading[..., None] * np.array(balance)).astype(np.float32)
    sigma = rng.uniform(*blur)
    noise_level = rng.uniform(*noise)
    raster = round(PATCH * rng.uniform(*samples))
    compression = int(rng.integers(quality[0], quality[1] + 1))

    def capture(texture):
        pixels = np.clip(texture * gain, 0, 1)
        pixels = cv2.GaussianBlur(pixels, (0, 0), sigma)
        if raster != PATCH:
            pixels = cv2.resize(pixels, (raster, raster), interpolation=cv2.INTER_AREA)
            pixels = cv2.resize(pixels, (PATCH, PATCH), interpolation=cv2.INTER_LINEAR)
        pixels += rng.normal(0, noise_level, pixels.shape).astype(np.float32)
        return jpg(np.uint8(np.clip(pixels, 0, 1) * 255 + .5), compression)

    return capture(positive), capture(negative)


def synthesize(raw, rows, split, count, seed):
    rng = np.random.default_rng(seed)
    sources = [r for r in rows if r["split"] == split and r["label"] == "defect_free"]
    images = {r["source"]: read_image(raw / (r["source"] + ".jpg"))
              for r in sources}
    cameras = list(CAMERAS)[:-1] if split != "test" else ["unseen_soft"]
    pixels, metadata = [], []
    for light in LIGHTS:
        for camera in cameras:
            for i in range(count):
                row = sources[int(rng.integers(len(sources)))]
                texture = sample_texture(images[row["source"]], row, rng)
                x, y = rng.uniform(10, PATCH - 10, 2)
                radius = np.exp(rng.uniform(np.log(.85), np.log(5.0)))
                negative = ("clean", "speck", "smudge", "fibre")[i % 4]
                positive = marking(texture, x, y, radius, "hole", rng)
                control = marking(texture, x, y, radius, negative, rng)
                pixels.extend(capture_pair(positive, control, light, camera, rng))
                metadata.extend(dict(light=light, camera=camera, source=row["source"],
                                     kind=kind, x=x, y=y, radius=radius)
                                for kind in ("hole", negative))
    return np.stack(pixels), metadata


class Pinhole(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 10, 5, padding=2), nn.ReLU(),
            nn.Conv2d(10, 12, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(12, 12, 3, padding=3, dilation=3), nn.ReLU(),
            nn.Conv2d(12, 1, 1),
        )

    def forward(self, image):
        # Remove local exposure offsets while retaining chroma and background tone.
        grey = image[:, :1] * .299 + image[:, 1:2] * .587 + image[:, 2:3] * .114
        smooth = F.avg_pool2d(grey, (1, 9), stride=1, padding=(0, 4))
        smooth = F.avg_pool2d(smooth, (9, 1), stride=1, padding=(4, 0))
        return self.layers(torch.cat(((grey - smooth) * 6, smooth, (image[:, :1] - grey) * 4), 1))


def tensor(pixels):
    return torch.from_numpy(np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))).float() / 255


def training_masks(records):
    yy, xx = np.mgrid[:PATCH, :PATCH]
    targets = []
    for row in records:
        distance = np.hypot(xx - row["x"], yy - row["y"])
        targets.append((distance <= max(1.6, row["radius"] * .65)) & (row["kind"] == "hole"))
    return torch.from_numpy(np.stack(targets))


def real_replay(raw, rows, seed):
    """Teach the detector about real backgrounds, cloth edges and annotated holes."""
    rng = np.random.default_rng(seed)
    grouped = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            grouped[row["source"]].append(row)
    patches, records = [], []
    for source, points in grouped.items():
        image = read_image(raw / (source + ".jpg"))
        holes = [r for r in points if r["label"] == "hole"]
        for edge in (512, LONG_EDGE, 960):
            h, w = image.shape[:2]
            scale = min(1, edge / max(w, h))
            pixels = cv2.resize(image, (round(w * scale), round(h * scale)),
                                interpolation=cv2.INTER_AREA)
            h, w = pixels.shape[:2]
            known = [(float(row["x"]) * w, float(row["y"]) * h) for row in holes]
            samples = [(x, y, "hole") for x, y in known for _ in range(4)]
            samples += [(float(r["x"]) * w, float(r["y"]) * h, "clean")
                        for r in points if r["label"] == "defect_free"]
            samples += [(rng.uniform(0, w), rng.uniform(0, h), "clean") for _ in range(30)]
            for x, y, kind in samples:
                ox, oy = rng.uniform(-10, 10, 2)
                left = int(np.clip(x - PATCH / 2 + ox, 0, w - PATCH))
                top = int(np.clip(y - PATCH / 2 + oy, 0, h - PATCH))
                u, v = x - left, y - top
                if kind == "hole" and not (BORDER <= u < PATCH - BORDER and BORDER <= v < PATCH - BORDER):
                    continue
                if kind == "clean" and any(left - 10 <= hx <= left + PATCH + 10
                                            and top - 10 <= hy <= top + PATCH + 10 for hx, hy in known):
                    continue
                patch = pixels[top:top + PATCH, left:left + PATCH]
                if rng.random() < .5:
                    patch = patch[:, ::-1]
                    u = PATCH - 1 - u
                patches.append(patch.copy())
                records.append(dict(kind=kind, source=source, x=u, y=v, radius=9,
                                    light="recorded", camera="recorded"))
    return np.stack(patches), records


@torch.no_grad()
def synthetic_scores(model, pixels, records):
    result = []
    for start in range(0, len(records), 96):
        scores = model(tensor(pixels[start:start + 96]))[:, 0].sigmoid().numpy()
        for score, row in zip(scores, records[start:start + 96]):
            region = score[BORDER:-BORDER, BORDER:-BORDER]
            dy, dx = np.unravel_index(region.argmax(), region.shape)
            x, y = dx + BORDER, dy + BORDER
            result.append(dict(**row, score=float(score[y, x]),
                               localized=bool(np.hypot(x - row["x"], y - row["y"]) <= 5)))
    return result


def real_views(raw, rows, split, sqa=False):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            groups[row["source"]].append(row)
    if sqa:
        known_sources = {r["source"] for r in rows}
        for row in read_rows(ANNOTATIONS.with_name("sqa_frames.csv")):
            source = row["source"]
            clip = source.rsplit("_", 1)[0]
            if source in known_sources or any(r["source"].startswith(clip + "_") and r["split"] != "test"
                                               for r in rows):
                raise ValueError(f"Audit frame overlaps a known frame or training/validation clip: {source}")
            for prefix, label in (("hole", "hole"), ("clean", "defect_free")):
                groups[row["source"]].append(dict(source=row["source"], label=label,
                                                  x=row[prefix + "_x"], y=row[prefix + "_y"]))
    result = []
    for source, points in groups.items():
        image = read_image(raw / (source + ".jpg"))
        h, w = image.shape[:2]
        holes = [(float(r["x"]), float(r["y"])) for r in points if r["label"] == "hole"]
        if holes:
            result.append((source, "full", image, holes))
        for row in points:
            if row["label"] == "hole":
                continue
            x, y = float(row["x"]), float(row["y"])
            side = min(h, w) * .21
            if any(abs(x - hx) * w < .72 * side and abs(y - hy) * h < .72 * side
                   for hx, hy in holes):
                continue
            left = round(np.clip(x * w - side / 2, 0, w - side))
            top = round(np.clip(y * h - side / 2, 0, h - side))
            result.append((source, "control", image[top:top + round(side), left:left + round(side)], []))
    return result


def real_scores(infer, views):
    result = []
    for source, view, image, holes in views:
        h, w = image.shape[:2]
        scale = min(1, LONG_EDGE / max(w, h))
        if scale < 1:
            image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        inputs = tensor(image[None]).numpy()
        start = perf_counter()
        heat = infer(inputs)[0, 0]
        elapsed = (perf_counter() - start) * 1000
        heat = 1 / (1 + np.exp(-heat))
        region = heat[BORDER:-BORDER, BORDER:-BORDER]
        dy, dx = np.unravel_index(region.argmax(), region.shape)
        hh, ww = heat.shape
        x, y = dx + BORDER, dy + BORDER
        distance = min((np.hypot(x - hx * ww, y - hy * hh) for hx, hy in holes), default=None)
        result.append(dict(source=source, view=view, x=float(x / ww), y=float(y / hh),
                           score=float(heat[y, x]), localized=bool(distance is not None and distance <= 12),
                           ms=round(elapsed, 2)))
    return result


def summary(rows, threshold, synthetic=False):
    key, label = ("kind", "hole") if synthetic else ("view", "full")
    positive = [r for r in rows if r[key] == label]
    negative = [r for r in rows if r[key] != label]
    return dict(holes=len(positive), localized=sum(r["score"] >= threshold and r["localized"] for r in positive),
                misplaced=sum(r["score"] >= threshold and not r["localized"] for r in positive),
                controls=len(negative), false_holes=sum(r["score"] >= threshold for r in negative))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "tmp/holes_drive")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/pinhole_camera")
    parser.add_argument("--pairs", type=int, default=120, help="Training pairs per lighting and camera combination")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--reuse", type=Path, help="Reuse synthetic splits from an earlier run")
    parser.add_argument("--real-replay", action="store_true", help="Include annotated training images and scene controls")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1229)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rows = read_rows(ANNOTATIONS)
    for key in ("source", "group"):
        splits = defaultdict(set)
        for row in rows:
            splits[row[key]].add(row["split"])
        if any(len(values) > 1 for values in splits.values()):
            raise ValueError(f"Shared {key} across data splits")
    data = {}
    for split, count, seed in (("train", args.pairs, 1229), ("val", 12, 729), ("test", 40, 701)):
        if args.reuse:
            with np.load(args.reuse / f"{split}.npz") as saved:
                images = saved["images"]
            records = read_rows(args.reuse / f"{split}.csv")
            for record in records:
                for key in ("x", "y", "radius"):
                    record[key] = float(record[key])
            data[split] = images, records
        else:
            data[split] = synthesize(args.raw, rows, split, count, seed)
        images, records = data[split]
        if not args.reuse:
            np.savez_compressed(args.out / f"{split}.npz", images=images)
            with (args.out / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
        print(split, len(images), "examples", flush=True)

    images, records = data["train"]
    replay_counts = {}
    if args.real_replay:
        replay_images, replay_records = real_replay(args.raw, rows, 916)
        replay_counts = {kind: sum(r["kind"] == kind for r in replay_records) for kind in ("hole", "clean")}
        print("recorded training patches", replay_counts, flush=True)
        images = np.concatenate((images, replay_images))
        records = records + replay_records
    masks = training_masks(records)
    recorded = torch.tensor([r["camera"] == "recorded" and r["kind"] == "hole" for r in records])
    model = Pinhole()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    val_views = real_views(args.raw, rows, "val")

    @torch.no_grad()
    def infer(x):
        return model(torch.from_numpy(x)).numpy()

    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        for batch in torch.randperm(len(images)).split(64):
            logits = model(tensor(images[batch.numpy()]))[:, 0, BORDER:-BORDER, BORDER:-BORDER]
            target = masks[batch, BORDER:-BORDER, BORDER:-BORDER]
            real_positive = recorded[batch]
            exact = target & ~real_positive[:, None, None]
            positive_loss = (F.softplus(-logits) * exact).sum() / exact.sum().clamp_min(1)
            # EXIF and annotation rounding limit localization in the recorded samples.
            strongest = logits.masked_fill(~target, -25).flatten(1).amax(1)
            positive_loss += (F.softplus(-strongest) * real_positive).mean() * .65
            negative = F.softplus(logits.masked_fill(target, -25)).flatten(1)
            loss = positive_loss + negative.topk(16, dim=1).values.mean() * 1.45 + negative.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_real = real_scores(infer, val_views)
        val_synthetic = synthetic_scores(model, *data["val"])
        for cut in np.arange(.40, .981, .02):
            cut = round(float(cut), 2)
            real = summary(val_real, cut)
            synth = summary(val_synthetic, cut, synthetic=True)
            rank = (.65 * (real["localized"] - real["misplaced"] - real["false_holes"] * 2) / real["holes"]
                    + .35 * (synth["localized"] - synth["misplaced"] - synth["false_holes"] * 2) / synth["holes"])
            if best is None or (rank, cut) > best[:2]:
                best = rank, cut, epoch, {key: value.detach().clone() for key, value in model.state_dict().items()}
        history.append(dict(epoch=epoch, loss=float(loss.detach()), cut=best[1], best_epoch=best[2]))
        print(history[-1], flush=True)

    _, threshold, epoch, weights = best
    model.load_state_dict(weights)
    model.eval()
    torch.save(weights, args.out / "model.pt")
    model_path = args.out / "pinhole.onnx"
    torch.onnx.export(model, (torch.zeros(1, 3, PATCH, PATCH),), str(model_path),
                      input_names=["image"], output_names=["heat"],
                      dynamic_axes={"image": {2: "height", 3: "width"}, "heat": {2: "height", 3: "width"}},
                      opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def onnx_infer(x):
        return session.run(["heat"], {"image": x})[0]

    probe = np.random.default_rng(8).random((1, 3, 128, 181), dtype=np.float32)
    error = float(np.max(np.abs(onnx_infer(probe) - infer(probe))))
    np.testing.assert_allclose(onnx_infer(probe), infer(probe), rtol=2e-4, atol=5e-5)
    test_synthetic = synthetic_scores(model, *data["test"])
    metrics = dict(threshold=threshold, epoch=epoch, onnx_max_abs_logit_error=error,
                   training_counts={key: len(value[0]) for key, value in data.items()},
                   recorded_training=replay_counts, history=history)
    for split, views in (("validation", val_views), ("test", real_views(args.raw, rows, "test")),
                         ("audit", real_views(args.raw, rows, "audit", sqa=True))):
        results = real_scores(onnx_infer, views)
        metrics[split] = dict(summary=summary(results, threshold), predictions=results)
        print(split, metrics[split]["summary"], flush=True)
    metrics["synthetic_test"] = {
        light: summary([r for r in test_synthetic if r["light"] == light], threshold, synthetic=True)
        for light in LIGHTS
    }
    validation_synthetic = synthetic_scores(model, *data["val"])
    metrics["synthetic_validation_by_camera"] = {
        camera: summary([r for r in validation_synthetic if r["camera"] == camera], threshold, synthetic=True)
        for camera in list(CAMERAS)[:-1]
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("selected", threshold, epoch, metrics["synthetic_test"], flush=True)


if __name__ == "__main__":
    main()
