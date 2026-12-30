"""Export the experimental 16-class checkpoint without changing the live model.

Run: .venv/Scripts/python.exe tools/export_greige_onnx.py
"""

import argparse
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "experiments/greige_15_afid_continued"
OUTPUT = ROOT / "static/greige_16.onnx"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    classes = json.loads((args.source / "classes.json").read_text(encoding="utf-8"))
    if classes != json.loads((ROOT / "experiments/greige_15/classes.json").read_text()):
        raise ValueError("Class order differs from the greige worker")
    torch.set_num_threads(4)
    torch.manual_seed(728950)
    model = mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(torch.load(args.source / "model.pt", map_location="cpu", weights_only=True))
    model.eval()

    sample = torch.randn(1, 3, 224, 224)
    candidate = args.output.with_suffix(".pending.onnx")
    torch.onnx.export(
        model, (sample,), str(candidate), input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    import onnxruntime as ort

    probe = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        expected = model(probe).numpy()
    got = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"]).run(
        ["logits"], {"input": probe.numpy()}
    )[0]
    drift = float(np.max(np.abs(expected - got)))
    if got.shape != (3, 16) or not np.isfinite(drift) or drift > 5e-5:
        candidate.unlink(missing_ok=True)
        raise RuntimeError(f"ONNX parity failed: shape {got.shape}, drift {drift}")
    candidate.replace(args.output)
    print(f"Exported {args.output} ({args.output.stat().st_size / 1e6:.1f} MB); max drift {drift:.2e}")


if __name__ == "__main__":
    main()
