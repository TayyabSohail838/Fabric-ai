"""Compare checkpoints on the same overlap-filtered, source-grouped holdouts."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

from train_greige_mixed import Images, REAL_CLASSES, evaluate, real_items, summary

ROOT = Path(__file__).resolve().parent.parent
RUNS = ("greige_15_afid_continued", "greige_15_img7289", "greige_15_img7289_sqa")


def main():
    classes = json.loads((ROOT / "experiments/greige_15/classes.json").read_text())
    transform = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                           T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    splits = {name: real_items(name, exclude_overlapping=True) for name in ("val", "test")}
    loaders = {name: DataLoader(Images(items, classes, transform), batch_size=64)
               for name, items in splits.items()}
    results = {"scope": "Same overlap-filtered archive holdouts for all checkpoints; not target-mill validation.",
               "holdout_counts": {name: len(items) for name, items in splits.items()}, "runs": {}}
    torch.set_num_threads(4)
    for name in RUNS:
        run = ROOT / "experiments" / name
        model = mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
        model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
        model.eval()
        results["runs"][name] = {}
        for split, loader in loaders.items():
            matrix, f1 = evaluate(model, loader, classes)
            results["runs"][name][split] = summary(matrix, f1, classes, REAL_CLASSES)
        print(name, {split: {key: round(results["runs"][name][split][key], 4)
                              for key in ("accuracy", "macro_f1")} for split in loaders}, flush=True)
    output = ROOT / "experiments/img7289_sqa_comparison.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
