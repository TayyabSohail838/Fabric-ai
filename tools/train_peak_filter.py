"""Learn which high-resolution peaks are true openings on multi-hole cloth."""
import json
from collections import Counter

import cv2
import numpy as np
import torch
from torch import nn

from compare_pinhole import open_model
from train_neps import nep
from train_pinhole import ROOT, read_image, tensor, marking, ANNOTATIONS, read_rows
from train_spot_review import mill_boxes, RAW, patch, SpotReview


OUT = ROOT / "experiments/peak_filter"


def candidates(image, detector):
    h,w = image.shape[:2]
    ratio = min(1,768/max(w,h))
    view = cv2.resize(image, (round(w*ratio),round(h*ratio)), interpolation=cv2.INTER_AREA)
    heat = detector.run(None,{"image":tensor(view[None]).numpy()})[0][0,0]
    region = heat[8:-8,8:-8]
    for _ in range(24):
        _, value, _, (x,y) = cv2.minMaxLoc(region)
        if value < 1.38:
            break
        region[max(0,y-9):y+10,max(0,x-9):x+10] = -100
        yield patch(view,x+8,y+8,48), (x+8)/view.shape[1], (y+8)/view.shape[0], value


def collect(split, detector):
    patches, targets, frames = [], [], []
    for source, ((w,h), boxes) in mill_boxes(split).items():
        image = read_image(RAW / (source+".jpg"))
        label = []
        for tile,x,y,heat in candidates(image,detector):
            distances = [np.hypot(x*w-u,y*h-v) / max(6,diameter) for u,v,diameter in boxes]
            closest = int(np.argmin(distances))
            match = closest if distances[closest] < .72 else -1
            label.append((len(patches), match, heat))
            patches.append(tile)
            targets.append(int(match >= 0))
        frames.append((source,len(boxes),label))
    for path in sorted((ROOT/"experiments/yolo_hole_localization/dataset/images"/split).glob("clean*.jpg")):
        label = []
        for tile,x,y,heat in candidates(read_image(path), detector):
            label.append((len(patches), -1, heat))
            patches.append(tile)
            targets.append(0)
        frames.append((path.name,0,label))
    return patches, targets, frames


def augment(patches, targets):
    rng = np.random.default_rng(571)
    for row in read_rows(ANNOTATIONS):
        if row["split"] != "train" or row["label"] != "defect_free":
            continue
        image = read_image(RAW / (row["source"]+".jpg"))
        h,w = image.shape[:2]
        for _ in range(75):
            x = (float(row["x"])+rng.uniform(-.05,.05))*w
            y = (float(row["y"])+rng.uniform(-.05,.05))*h
            tile = patch(image,x,y,min(w,h)*rng.uniform(.05,.14)).astype(np.float32)/255
            r = rng.uniform(2,7)
            x,y = rng.uniform(22,26,2)
            hole = marking(tile,x,y,r,"hole",rng)
            tuft = nep(tile,x,y,r,rng)
            for a,label in [(hole,1),(tuft,2),(tile,0)]:
                blurred = cv2.GaussianBlur(a,(0,0),rng.uniform(.15,.8))
                patches.append(np.uint8(np.clip(blurred,0,1)*255))
                targets.append(label)


def measure(scores, frames, minimum, floor):
    totals = Counter()
    for name,n,points in frames:
        matches = set()
        for i,truth,heat in points:
            if scores[i] < minimum or heat < floor:
                continue
            if truth >= 0 and truth not in matches:
                matches.add(truth)
            else:
                totals["extra" if n else "clean_flags"] += 1
        totals["found"] += len(matches)
        totals["targets"] += n
    return dict(totals)


@torch.no_grad()
def infer(model, images):
    model.eval()
    return torch.cat([model(batch).softmax(1)[:,1] for batch in images.split(96)]).numpy()


def train():
    torch.manual_seed(551)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=False)
    detector = open_model(ROOT/"static/pinhole_camera.onnx")
    patches, targets, _ = collect("train",detector)
    positives = [a for a,b in zip(patches,targets) if b == 1]
    print("Real peak counts",Counter(targets),flush=True)
    patches.extend(positives*22)
    targets.extend([1]*(22*len(positives)))
    augment(patches,targets)
    images = tensor(np.stack(patches))
    labels = torch.tensor(targets)
    val, _, frames = collect("val",detector)
    validation = tensor(np.stack(val))
    model = SpotReview()
    model.load_state_dict(torch.load(ROOT/"experiments/spot_review/model.pt",weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0007)
    best = None
    for epoch in range(1,10):
        model.train()
        for idx in torch.randperm(len(images)).split(64):
            x = images[idx].rot90(int(torch.randint(4,())),(2,3))
            loss = nn.functional.cross_entropy(model(x),labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scores = infer(model,validation)
        for threshold in (.45,.55,.65,.75,.85,.9,.95,.98):
            for floor in (1.4,2.2,2.9,3.4):
                stats = measure(scores,frames,threshold,floor)
                rank = (stats["found"] - stats.get("extra",0)*1.5 - stats.get("clean_flags",0)*2,
                        threshold,floor)
                if best is None or rank > best:
                    best, selected, chosen = rank, epoch, stats
                    torch.save(model.state_dict(), OUT/"model.pt")
        print(epoch,best,chosen,flush=True)
    audit(model, detector, best, selected, chosen, len(images))


def audit(model, detector, best, selected, chosen, count):
    model.load_state_dict(torch.load(OUT/"model.pt",weights_only=True))
    test, _, frames = collect("test",detector)
    x = tensor(np.stack(test))
    scores = infer(model,x)
    path = OUT/"peak.onnx"
    torch.onnx.export(model,(x[:1],),str(path),opset_version=17,input_names=["image"],
                      output_names=["scores"],dynamo=False,
                      dynamic_axes={"image":{0:"batch"},"scores":{0:"batch"}})
    logits = open_model(path).run(None,{"image":x.numpy()})[0]
    actual = torch.tensor(logits).softmax(1)[:,1].numpy()
    np.testing.assert_allclose(actual,scores,atol=5e-5)
    np.testing.assert_array_equal(actual >= best[1], scores >= best[1])
    result = dict(epoch=selected,minimum=best[1],floor=best[2],training=count,
                  max_score_delta=float(abs(actual-scores).max()),
                  validation=chosen,test=measure(scores,frames,*best[1:]))
    for split in ("val","test"):
        pixels,_,groups = collect(split,detector)
        batch = tensor(np.stack(pixels))
        def predict(path):
            output = open_model(path).run(None,{"image":batch.numpy()})[0]
            return torch.tensor(output).softmax(1)[:,1].numpy()
        probabilities = predict(path)
        check = predict(ROOT/"static/spot_review.onnx")
        joint = probabilities * check
        if split == "val":
            options = []
            for cutoff in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
                for floor in (1.4,2.2,2.9,3.4):
                    stats = measure(joint,groups,cutoff,floor)
                    if not stats.get("extra") and not stats.get("clean_flags"):
                        options.append((stats["found"],cutoff,floor))
            _,cutoff,floor = max(options)
        result[split+"_joint"] = dict(cutoff=cutoff,floor=floor,counts=measure(joint,groups,cutoff,floor))
    print(result)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    train()
