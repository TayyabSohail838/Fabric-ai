"""Train and evaluate the isolated YOLO +300 experiment."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "plus300" / "yolo"
os.environ.setdefault("YOLO_CONFIG_DIR", str(OUT / "cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO, settings  # noqa: E402


def main() -> None:
    settings.update({"sync": False})
    run = OUT / "runs" / "fabric_plus300"
    last = run / "weights" / "last.pt"
    if last.exists():
        model = YOLO(last)
        model.train(resume=True)
    else:
        YOLO("D:/fabric_data/yolo/yolo11n.pt").train(
            data=str(OUT / "data.yaml"), epochs=25, imgsz=416, batch=8,
            device="cpu", workers=0, cache=False, amp=False, plots=False,
            seed=0, patience=8, project=str(run.parent), name=run.name,
            exist_ok=True, degrees=0.0, fliplr=0.5, flipud=0.5,
            scale=0.3, mosaic=0.5, close_mosaic=5,
        )
    best = run / "weights" / "best.pt"
    report = {}
    for split in ("val_real", "test_real"):
        result = YOLO(best).val(
            data="D:/fabric_data/yolo/ds/" + split + ".yaml",
            imgsz=416, batch=8, workers=0, device="cpu", plots=False,
            verbose=False, project=str(OUT / "runs"), name="eval_" + split,
            exist_ok=True,
        )
        report[split] = {"mAP50": float(result.box.map50),
                         "mAP50-95": float(result.box.map),
                         "precision": float(result.box.mp),
                         "recall": float(result.box.mr)}
        print(split, report[split], flush=True)
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2))
    print("finished YOLO +300", flush=True)


if __name__ == "__main__":
    main()
