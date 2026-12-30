/* Defect boxes (YOLO11n). Runs apart from the page, so it can't block the camera,
   verdict or Auto-stop. Pixels come in, boxes go out; nothing leaves the device.

   In:  { id, pixels, pad }  416x416 RGBA, letterboxed; pad = { x, y, w, h }
   Out: { ready } | { failed } | { id, boxes } | { id, error }
   boxes: [{ cls, conf, box: [x0, y0, x1, y1] }], as fractions of the picture.
   cls: 0 hole, 1 horizontal, 2 lines, 3 stain, 4 verticle (yolo/build_dataset.py). */
"use strict";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/"; // same version as index.html
const SIDE = 416;
const PIXELS = SIDE * SIDE;
const MIN_CONF = 0.4; // what the README's real-photo results were measured at
const MIN_HOLE_CONF = 0.55;
const MAX_OVERLAP = 0.5;
const MAX_BOXES = 20;

const ready = (async () => {
  importScripts(ORT + "ort.min.js");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  // vercel.json caches this for a year, so bump ?v= whenever it is replaced.
  return ort.InferenceSession.create("fabric_yolo.onnx?v=1", {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
})();
const fineHoles = ready.then(() => ort.InferenceSession.create("fabric_yolo_holes.onnx?v=1", {
  executionProviders: ["wasm"],
  graphOptimizationLevel: "all",
})).catch(error => {
  console.warn("[boxes] Fine hole detector unavailable:", error);
  return null;
});
ready.then(
  () => postMessage({ ready: true }),
  (err) => postMessage({ failed: String((err && err.message) || err) })
);

let queue = Promise.resolve(); // one picture at a time
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      postMessage({ id: data.id, boxes: await detect(data.pixels, data.pad) });
    } catch (err) {
      postMessage({ id: data.id, error: String((err && err.message) || err) });
    }
  });
};

async function detect(rgba, pad) {
  const session = await ready;
  const input = new Float32Array(3 * PIXELS);
  for (let i = 0, p = 0; i < PIXELS; i++, p += 4) {
    input[i] = rgba[p] / 255;
    input[PIXELS + i] = rgba[p + 1] / 255;
    input[2 * PIXELS + i] = rgba[p + 2] / 255;
  }
  const base = await findBoxes(session, input, pad, MIN_CONF);
  const focused = await fineHoles;
  if (!focused) return base;
  const holes = await findBoxes(focused, input, pad, MIN_HOLE_CONF, true);
  const additions = holes.filter(hole => !base.some(existing =>
    existing.cls === 0 && sameOpening(existing.box, hole.box)
  ));
  const distinct = base.filter(existing => !(
    (existing.cls === 1 || existing.cls === 3) &&
    additions.some(hole => overlap(existing.box, hole.box) >= .75)
  ));
  return distinct.concat(additions);
}

async function findBoxes(session, input, pad, minConf, onlyHoles = false) {
  const result = await session.run({
    [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIDE, SIDE]),
  });
  const { data, dims } = result[session.outputNames[0]]; // [1, 4 + classes, anchors]
  const classes = dims[1] - 4;
  const n = dims[2];

  const found = [];
  for (let i = 0; i < n; i++) {
    let cls = 0;
    for (let c = 1; c < classes; c++) if (data[(4 + c) * n + i] > data[(4 + cls) * n + i]) cls = c;
    const conf = data[(4 + cls) * n + i];
    if (conf < minConf || (onlyHoles && cls !== 0)) continue;
    const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
    const fx = (v) => Math.min(1, Math.max(0, (v - pad.x) / pad.w));
    const fy = (v) => Math.min(1, Math.max(0, (v - pad.y) / pad.h));
    const box = [fx(cx - w / 2), fy(cy - h / 2), fx(cx + w / 2), fy(cy + h / 2)];
    if (area(box) > 0) found.push({ cls, conf, box });
  }
  found.sort((a, b) => b.conf - a.conf);

  // Where boxes of one type overlap, keep the surest.
  const kept = [];
  for (const d of found) {
    if (kept.length >= MAX_BOXES) break;
    if (kept.every((k) => k.cls !== d.cls || overlap(k.box, d.box) < MAX_OVERLAP)) kept.push(d);
  }
  return kept;
}

function intersection(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return w * h;
}

function area(box) {
  return (box[2] - box[0]) * (box[3] - box[1]);
}

function overlap(a, b) {
  const shared = intersection(a, b);
  return shared / (area(a) + area(b) - shared + 1e-9);
}

function sameOpening(a, b) {
  return intersection(a, b) >= .5 * Math.min(area(a), area(b));
}
