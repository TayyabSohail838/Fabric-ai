"""Local-only preview for the experimental 15-defect greige classifier.

Run: python tools/greige_preview_server.py --port 8002
This does not change or serve the production six-class app.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
RUN = Path(os.environ.get("GREIGE_RUN", str(ROOT / "experiments/greige_15")))
CLASSES = json.loads((RUN / "classes.json").read_text(encoding="utf-8"))
MODEL = mobilenet_v3_small(weights=None)
MODEL.classifier[3] = torch.nn.Linear(MODEL.classifier[3].in_features, len(CLASSES))
MODEL.load_state_dict(torch.load(RUN / "model.pt", map_location="cpu", weights_only=True))
MODEL.eval()
torch.set_grad_enabled(False)
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
app = FastAPI(title="Greige 15-class local preview")

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>Greige fabric preview</title>
<style>body{font:16px system-ui,sans-serif;margin:0;background:#e8e3d7;color:#222}main{max-width:980px;margin:auto;padding:24px}h1{margin:0 0 8px}p{line-height:1.45}.notice{background:#fff3ca;padding:12px;border-left:4px solid #b78317}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}.panel{background:white;padding:16px;border-radius:10px}video,canvas,img{max-width:100%;background:#ddd}video{width:100%}button,input{font:inherit;margin:8px 8px 8px 0}button{padding:9px 15px;cursor:pointer}ol{padding-left:26px}li{padding:5px 0}strong{font-size:1.2em}@media(max-width:700px){.grid{grid-template-columns:1fr}}</style>
<main><h1>Greige fabric inspection preview</h1><p class="notice">Experimental model trained on synthetic images. A prediction is a visual trial, not a mill inspection decision. Validate with labeled real greige fabric before use.</p>
<div class="grid"><section class="panel"><h2>Camera</h2><video id="video" autoplay playsinline muted></video><br><button id="start">Start camera</button><button id="scan" disabled>Inspect frame</button><button id="live" disabled>Start live scan</button><canvas id="canvas" width="256" height="256" hidden></canvas></section>
<section class="panel"><h2>Image file</h2><input id="file" type="file" accept="image/jpeg,image/png"><div><img id="preview" alt="Selected fabric preview"></div><h2>Prediction</h2><div id="status">Choose an image or start the camera.</div><ol id="results"></ol></section></div></main>
<script>
const video=document.getElementById('video'),canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d');
const status=document.getElementById('status'),results=document.getElementById('results');let stream=null,timer=null,busy=false;
async function predict(blob){if(busy)return;busy=true;status.textContent='Inspecting…';try{const response=await fetch('/predict',{method:'POST',headers:{'Content-Type':blob.type||'image/jpeg'},body:blob});const data=await response.json();if(!response.ok)throw Error(data.detail||'Request failed');results.replaceChildren();for(const item of data.top){let li=document.createElement('li');li.textContent=item.label.replaceAll('_',' ')+' — '+(item.probability*100).toFixed(1)+'%';results.append(li)}status.innerHTML='<strong>'+data.top[0].label.replaceAll('_',' ')+'</strong> (experimental)'}catch(e){status.textContent=e.message}finally{busy=false}}
async function frame(){if(!stream)return;const w=video.videoWidth,h=video.videoHeight;if(!w||!h)return;const side=Math.min(w,h),x=(w-side)/2,y=(h-side)/2;ctx.drawImage(video,x,y,side,side,0,0,256,256);canvas.toBlob(b=>{if(b)predict(b)},'image/jpeg',0.9)}
document.getElementById('start').onclick=async()=>{try{stream=await navigator.mediaDevices.getUserMedia({video:true});video.srcObject=stream;document.getElementById('scan').disabled=false;document.getElementById('live').disabled=false;status.textContent='Camera ready. Point it at fabric and inspect a frame.'}catch(e){status.textContent='Camera unavailable: '+e.message}};
document.getElementById('scan').onclick=frame;document.getElementById('live').onclick=e=>{if(timer){clearInterval(timer);timer=null;e.target.textContent='Start live scan'}else{frame();timer=setInterval(frame,1000);e.target.textContent='Stop live scan'}};
document.getElementById('file').onchange=async e=>{const f=e.target.files[0];if(!f)return;document.getElementById('preview').src=URL.createObjectURL(f);await predict(f)};
</script></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/health")
def health():
    return {"status": "ok", "classes": CLASSES, "model": str(RUN)}


@app.post("/predict")
async def predict(request: Request):
    if request.headers.get("content-type", "").split(";")[0] not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Send a JPEG or PNG image")
    data = await request.body()
    if len(data) > 5_000_000:
        raise HTTPException(413, "Image exceeds 5 MB")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG") or image.width * image.height > 16_000_000:
                raise HTTPException(400, "Unsupported or oversized image")
            image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, "Invalid image") from exc
    array = np.asarray(image, np.float32) / 255
    array = np.ascontiguousarray(((array - MEAN) / STD).transpose(2, 0, 1))
    with torch.no_grad():
        probability = torch.softmax(MODEL(torch.from_numpy(array).unsqueeze(0)), 1)[0].tolist()
    order = sorted(range(len(CLASSES)), key=lambda i: probability[i], reverse=True)
    return {"top": [{"label": CLASSES[i], "probability": round(probability[i], 6)} for i in order[:5]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=args.port)
