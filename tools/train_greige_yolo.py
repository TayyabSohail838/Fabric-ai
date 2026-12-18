"""Train a separate experimental YOLO detector for the 13 added greige labels.

Keeps the existing five-class detector untouched. The dataset is built by
tools/build_greige_yolo.py and copied to D:/fabric_data/yolo/greige_13/ds
when the C: drive lacks training space.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORK = Path("D:/fabric_data/yolo/greige_13")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--init", type=Path, default=Path("D:/fabric_data/yolo/runs/fabric/weights/best.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--name", default="greige_13")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    data = args.work / "ds/data.yaml"
    if not data.exists() or not args.init.exists():
        parser.error("dataset or initial YOLO weights missing")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.work / "cfg"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    run = args.work / "runs" / args.name
    if args.resume:
        model = YOLO(run / "weights/last.pt")
        model.train(resume=True)
    else:
        model = YOLO(args.init)
        model.train(
            data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device="cpu", workers=0, cache=False, amp=False, plots=False,
            seed=17, patience=5, project=str(run.parent), name=run.name,
            exist_ok=True, freeze=args.freeze, degrees=0.0, fliplr=0.5, flipud=0.5,
            scale=0.25, mosaic=0.3, close_mosaic=2,
        )
    best = run / "weights/best.pt"
    trained = YOLO(best)
    report = {}
    for name in ("val_real", "test_real"):
        manifest = args.work / "ds" / f"{name}.yaml"
        result = trained.val(
            data=str(manifest), imgsz=args.imgsz, batch=args.batch, workers=0,
            device="cpu", plots=False, verbose=False,
            project=str(args.work / "runs"), name=f"{args.name}_eval_{name}", exist_ok=True,
        )
        report[name] = {
            "images": len((args.work / "ds" / f"{name}.txt").read_text().splitlines()),
            "map50": float(result.box.map50), "precision": float(result.box.mp),
            "recall": float(result.box.mr),
            "ap50_per_class": {result.names[int(c)]: float(ap)
                               for c, ap in zip(result.box.ap_class_index, result.box.ap50)},
        }
        print(name, json.dumps(report[name]), flush=True)
    (args.work / "evaluation.json").write_text(json.dumps(report, indent=2))
    onnx = Path(trained.export(format="onnx", imgsz=416, opset=17, simplify=False, dynamic=False))
    print("Exported:", onnx, flush=True)


if __name__ == "__main__":
    main()
