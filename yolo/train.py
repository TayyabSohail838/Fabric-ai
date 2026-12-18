"""Train the YOLO nano detector on CPU. Every epoch is saved, so it can resume.

    python yolo/train.py                       # start
    python yolo/train.py --resume              # carry on after an interruption
    python yolo/train.py --finish              # score the best model and export it

--finish writes yolo/fabric_yolo.onnx, the file yolo/app.py runs.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("YOLO_WORK", "D:/fabric_data/yolo"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "cfg"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
RUN = WORK / "runs" / "fabric"


def finish() -> None:
    from ultralytics import YOLO

    best = RUN / "weights" / "best.pt"
    model = YOLO(best)
    report = {}
    for name in ("val_real", "val_synth", "test_real", "test_synth"):
        r = model.val(data=str(WORK / "ds" / f"{name}.yaml"), imgsz=416, batch=8, workers=0,
                      device="cpu", plots=False, verbose=False, project=str(WORK / "runs"),
                      name=f"eval_{name}", exist_ok=True)
        b = r.box
        report[name] = {
            "mAP50": float(b.map50), "mAP50-95": float(b.map),
            "precision": float(b.mp), "recall": float(b.mr),
            "AP50_per_class": {r.names[int(c)]: float(a) for c, a in zip(b.ap_class_index, b.ap50)},
        }
        print(name, json.dumps(report[name]), flush=True)
    (WORK / "eval_yolo.json").write_text(json.dumps(report, indent=1))
    onnx = Path(YOLO(best).export(format="onnx", imgsz=416, opset=17, simplify=False, dynamic=False))
    shutil.copy2(onnx, HERE / "fabric_yolo.onnx")
    print("wrote", HERE / "fabric_yolo.onnx", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--finish", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # no usage reporting

    if args.finish:
        return finish()
    if sys.platform == "win32":  # keep the laptop awake while this process runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    if args.resume:
        YOLO(RUN / "weights" / "last.pt").train(resume=True)
    else:
        YOLO(WORK / "yolo11n.pt").train(
            data=str(WORK / "ds" / "data.yaml"), epochs=args.epochs, imgsz=416, batch=args.batch,
            device="cpu", workers=0, cache=False, amp=False, plots=False, seed=0, patience=8,
            project=str(RUN.parent), name=RUN.name, exist_ok=True,
            # No rotation: turning a horizontal defect on its side would make its label wrong.
            degrees=0.0, fliplr=0.5, flipud=0.5, scale=0.3, mosaic=0.5, close_mosaic=5,
        )
    finish()


if __name__ == "__main__":
    main()
