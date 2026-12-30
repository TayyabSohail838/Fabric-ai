"""Rebuild the greige evaluation from files, then check checkpoint and ONNX outputs."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torchvision.models import mobilenet_v3_small

from train_greige_mixed import ROOT, real_items, synthetic_items

DATA = ROOT / "data"
RUN = ROOT / "experiments/greige_15_img7289_50_preserve"
ONNX = ROOT / "static/greige_img7289_50.onnx"
LABELS = json.loads((RUN / "classes.json").read_text())


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_data(result):
    new, old = DATA / "synthetic_img7289_50", DATA / "synthetic_img7289"
    rows = read_csv(new / "manifest.csv")
    assert Counter(r["label"] for r in rows) == Counter(dict.fromkeys(LABELS[1:], 50))
    assert {new/r["path"] for r in rows} == set(new.rglob("*.jpg"))
    seen = {digest(p) for p in old.rglob("train/*/*.jpg")}
    frames = defaultdict(list)
    for r in rows:
        p = new / r["path"]
        assert p.parent == new/"train"/r["label"]
        assert r["source_group"] == "IMG_7289_one_clip_train_only"
        sha = digest(p)
        assert sha == r["sha256"] and sha not in seen
        seen.add(sha)
        frames[ROOT/r["source"]].append(r)
    changes = []
    for source, group in frames.items():
        assert source.parent == ROOT/"real_greige_samples/IMG_7289_2026-12-17/frames_unreviewed"
        with Image.open(source) as f:
            frame = f.convert("RGB")
        coords = []
        for r in group:
            x,y,n = (int(r[k]) for k in ("crop_x","crop_y","crop_side"))
            assert n == 256 and 0 <= x <= frame.width-n and 0 <= y <= frame.height-n
            assert all(abs(x-a) >= n or abs(y-b) >= n for a,b in coords)
            coords.append((x,y))
            base = frame.crop((x,y,x+n,y+n))
            assert base.convert("L").getextrema()[0] >= 95
            with Image.open(new/r["path"]) as im:
                assert im.mode == "RGB" and im.size == (n,n) and im.format == "JPEG"
                delta = np.abs(np.asarray(im, dtype=np.int16)-np.asarray(base))
                changes.append(int((delta.max(axis=2)>12).sum()))
    result["clip"] = dict(images=len(rows), distinct_frames=len(frames),
                          min_changed_pixels_over_12=min(changes), counts=dict(Counter(r["label"] for r in rows)))
    train, synth = synthetic_items(DATA/"synthetic_greige_15")
    train += [(new/r["path"], r["label"]) for r in rows]
    train += [(old/r["path"], r["label"]) for r in read_csv(old/"manifest.csv")]
    base = read_csv(DATA/"manifest.csv")
    extra = read_csv(DATA/"greige_real_extra/manifest.csv")
    sources = {DATA/r["split"]/r["file"]:r["group"] for r in base}
    sources.update({DATA/"greige_real_extra"/r["path"]:r["group"] for r in extra})
    groups, pixels = {}, {}
    parts, keys, training_files = {}, {}, {}
    def pixel_key(p):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            return (rgb.size, hashlib.sha256(rgb.tobytes()).digest())
    afid = DATA/"greige_afid_split"
    sources.update({afid/r["path"]:"afid:"+r["source_group"] for r in read_csv(afid/"manifest.csv")})
    for split in ("train","val","test"):
        photos = real_items(split, exclude_overlapping=True)
        controls = [(p,"defect_free") for p in sorted((afid/split/"defect_free").glob("*.jpg"))]
        groups[split] = {sources[p] for p,_ in photos+controls}
        if split == "train":
            groups[split].update(r["group"] for r in base if r["split"] == "train")
        items = photos + controls + (train if split == "train" else synth if split == "val" else [])
        pixels[split] = set()
        for p,_ in items:
            key = pixel_key(p)
            pixels[split].add(key)
            keys[p] = key
            if split == "train":
                training_files[key] = p
        result[split] = dict(archive=len(photos), controls=len(controls), total=len(items),
                             duplicate_pixels_within_split=len(items)-len(pixels[split]),
                             excluded=len(real_items(split))-len(photos))
        if split != "train":
            parts["archive_"+split] = photos
            parts["afid_"+split] = controls
        print(split, result[split], flush=True)
    for a,b in (("train","val"),("train","test"),("val","test")):
        result[a+"_"+b] = dict(archive_group_overlap=len(groups[a]&groups[b]),
                               identical_pixel_overlap=len(pixels[a]&pixels[b]))
    # Check remaining original training labels used by the pretrained backbone too.
    for r in base:
        p = DATA/"train"/r["file"]
        if r["split"] == "train" and p not in keys and p.is_file():
            training_files.setdefault(pixel_key(p), p)
    with (RUN/"sqa_exclusions.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["split","file","group","reason","matching_file"])
        for split in ("val","test"):
            photos = parts["archive_"+split]
            shared = {sources[p] for p,_ in photos if keys[p] in training_files}
            kept, seen_keys = [], {}
            for p,label in photos:
                key = keys[p]
                match = training_files.get(key) or seen_keys.get(key)
                if key in training_files:
                    reason = "training duplicate"
                elif sources[p] in shared:
                    reason = "related source"
                elif key in seen_keys:
                    reason = "repeated holdout"
                else:
                    kept.append((p,label))
                    seen_keys[key] = p
                    continue
                writer.writerow([split,p.relative_to(ROOT).as_posix(),sources[p],reason,
                                 match.relative_to(ROOT).as_posix() if match else ""])
            parts["filtered_"+split] = kept
            result[split]["excluded_groups"] = sorted(shared)
    parts["synthetic_val"] = synth
    parts["new_training_fit"] = [(new/r["path"], r["label"]) for r in rows]
    parts["clip_control_fit"] = [(p,"defect_free") for p in sorted((old/"train/defect_free").glob("*.jpg"))]
    return parts


def preprocess(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((224,224), Image.Resampling.BILINEAR)
    a = np.asarray(rgb, np.float32)/255
    a = (a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return a.transpose(2,0,1)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    assert LABELS == json.loads((ROOT/"experiments/greige_15/classes.json").read_text())
    saved = json.loads((RUN/"metrics.json").read_text())
    expected = {**saved["history"][saved["selected_epoch"]], **saved[RUN.name]}
    result = {"checkpoint_sha256":digest(RUN/"model.pt"), "onnx_sha256":digest(ONNX), "labels":LABELS}
    parts = audit_data(result)
    assert result["train"]["total"] == saved["training"]["total"]
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(LABELS))
    model.load_state_dict(torch.load(RUN/"model.pt",map_location="cpu",weights_only=True))
    model.eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(ONNX), options, providers=["CPUExecutionProvider"])
    original = ort.InferenceSession(str(ROOT/"static/greige_16.onnx"), options, providers=["CPUExecutionProvider"])
    errors = []
    for name, items in parts.items():
        matrix = np.zeros((len(LABELS),len(LABELS)),int)
        drift, disagreements, prob_diff = 0., 0, 0.
        baseline = np.zeros_like(matrix)
        for i in range(0,len(items),32):
            batch = items[i:i+32]
            x = np.ascontiguousarray(np.stack([preprocess(p) for p,_ in batch]))
            scores = session.run(["logits"], {"input":x})[0]
            reference = model(torch.from_numpy(x)).numpy()
            assert scores.shape == (len(batch),16) and np.isfinite(scores).all() and np.isfinite(reference).all()
            drift = max(drift,float(np.max(np.abs(scores-reference))))
            prob_diff = max(prob_diff,float((torch.from_numpy(scores).softmax(1) -
                                              torch.from_numpy(reference).softmax(1)).abs().max()))
            if name.startswith("filtered_") or name == "clip_control_fit":
                guesses = original.run(None,{"input":x})[0].argmax(1)
                for (_,label),guess in zip(batch,guesses):
                    baseline[LABELS.index(label),guess] += 1
            disagreements += int((scores.argmax(1)!=reference.argmax(1)).sum())
            for (path,truth), pred in zip(batch,scores.argmax(1)):
                matrix[LABELS.index(truth),pred] += 1
                if LABELS[pred] != truth:
                    errors.append((name, path.relative_to(ROOT).as_posix(), truth, LABELS[pred]))
        tp = matrix.diagonal()
        present = matrix.sum(1)>0
        f1 = 2*tp/np.maximum(1,matrix.sum(0)+matrix.sum(1))
        result[name] = dict(count=len(items), correct=int(tp.sum()), macro_f1=float(f1[present].mean()),
                            max_logit_difference=drift, max_probability_difference=prob_diff,
                            top1_disagreements=disagreements,
                            confusion=matrix.tolist())
        if baseline.sum():
            result[name]["original_correct"] = int(baseline.trace())
            result[name]["original_macro_f1"] = float((2*baseline.diagonal()/
                np.maximum(1,baseline.sum(0)+baseline.sum(1)))[present].mean())
        if name in expected:
            result[name]["matches_recorded_matrix"] = matrix.tolist() == expected[name]["confusion"]
        print(name, {k:v for k,v in result[name].items() if k!="confusion"}, flush=True)
    with (RUN/"sqa_errors.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset","file","label","predicted"])
        writer.writerows(errors)
    (RUN/"sqa.json").write_text(json.dumps(result,indent=2))
    failures = [k+" logit drift above 0.00005" for k in parts if result[k]["max_logit_difference"] > 5e-5]
    failures += [k+" prediction mismatch" for k in parts if result[k]["top1_disagreements"]
                 or not result[k].get("matches_recorded_matrix", True)]
    failures += [k+" "+field for k,d in result.items() if isinstance(d,dict)
                 for field,v in d.items() if field.endswith("_overlap") and v]
    if failures:
        raise SystemExit("SQA failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
