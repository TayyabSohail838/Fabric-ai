"""Live fabric defect detection with YOLO, on this computer only.

    python yolo/app.py            # opens http://localhost:8002/

The page sends camera frames to this process, which returns a box and a defect
type for each defect. Frames are held in memory only and never saved.
"""

from __future__ import annotations

import argparse
import io
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware

HERE = Path(__file__).resolve().parent
MODEL = HERE / "fabric_yolo.onnx"
SIZE = 416
# Order fixed by yolo/build_dataset.py.
LABELS = ["Hole", "Horizontal", "Lines", "Stain", "Vertical"]
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
IOU = 0.5
MAX_BOXES = 50


class Detector:
    def __init__(self, path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4  # leave some cores for the browser and camera
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.lock = threading.Lock()  # one frame at a time

    def __call__(self, img: Image.Image, conf: float) -> list[dict]:
        W, H = img.size
        scale = min(SIZE / W, SIZE / H)
        w, h = max(1, round(W * scale)), max(1, round(H * scale))
        px, py = (SIZE - w) // 2, (SIZE - h) // 2
        canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))  # YOLO's padding grey
        canvas.paste(img.resize((w, h), Image.BILINEAR), (px, py))
        x = (np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
        with self.lock:
            out = self.session.run(None, {self.input: x})[0][0]  # (4 + classes, anchors)

        scores = out[4:]
        cls = scores.argmax(0)
        best = scores.max(0)
        keep = best >= conf
        if not keep.any():
            return []
        cx, cy, bw, bh = out[:4, keep]
        cls, best = cls[keep], best[keep]
        boxes = np.stack([cx - bw / 2 - px, cy - bh / 2 - py, cx + bw / 2 - px, cy + bh / 2 - py], 1)
        boxes = (boxes / np.array([w, h, w, h])).clip(0, 1)  # fractions of the image
        return [
            {"label": LABELS[cls[i]], "conf": round(float(best[i]), 3),
             "box": [round(float(v), 4) for v in boxes[i]]}
            for i in nms(boxes, best, cls)
        ]


def nms(boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray) -> list[int]:
    """Keep the best box where boxes of the same type overlap."""
    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size and len(keep) < MAX_BOXES:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        tl = np.maximum(boxes[i, :2], boxes[rest, :2])
        br = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = (br - tl).clip(0).prod(1)
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[(iou < IOU) | (cls[rest] != cls[i])]
    return keep


app = FastAPI(title="Fabric defect detection (YOLO)", docs_url=None, redoc_url=None)
# Refuse other hostnames, so another website can't reach this server through DNS tricks.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
detector: Detector | None = None


@app.get("/")
def page():
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})


def run(raw: bytes, conf: float) -> dict:
    try:
        img = Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"])
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "Image has more than 16 megapixels.")
        img = img.convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Not a readable JPEG or PNG image.")
    t = time.perf_counter()
    found = detector(img, conf)
    return {"detections": found, "ms": round((time.perf_counter() - t) * 1000, 1)}


@app.post("/api/detect")
async def detect(request: Request, conf: float = 0.4):
    if not 0.05 <= conf <= 0.95:
        raise HTTPException(400, "conf must be between 0.05 and 0.95.")
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "Image is larger than 10 MB.")
    return await run_in_threadpool(run, bytes(raw), conf)


def main() -> None:
    global detector
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}\nTrain it first: python yolo/train.py")
    detector = Detector(args.model)
    url = f"http://localhost:{args.port}/"
    print(f"Live defect detection: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        threading.Timer(1, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
