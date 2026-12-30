/* Check high-resolution pinhole candidates in a single batch of 48 px patches. */
"use strict";
importScripts("model-source.js?v=1");

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const BORDER = 8, PATCH = 48;
const ready = (async () => {
  importScripts(ORT + "ort.min.js");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const detector = await ort.InferenceSession.create(inspectionModels.source("pinhole_camera.onnx?v=1"), options);
  const verifier = await ort.InferenceSession.create(inspectionModels.source("pinhole_peak.onnx?v=1"), options);
  return [detector, verifier];
})();
ready.then(() => postMessage({ready: true}), error => postMessage({failed: String(error)}));

function peaks(heat, width, height) {
  const results = [];
  for (let i = 0; i < 24; i++) {
    let best = 0, score = 0;
    for (let y = BORDER; y < height - BORDER; y++) {
      for (let x = BORDER; x < width - BORDER; x++) {
        const index = y * width + x;
        if (heat[index] > score) { best = index; score = heat[index]; }
      }
    }
    if (score < 2.2) break;
    const x = best % width, y = Math.floor(best / width);
    results.push({ x, y, score });
    for (let row = Math.max(BORDER, y - 9); row < Math.min(height - BORDER, y + 10); row++) {
      heat.fill(-Infinity, row * width + Math.max(BORDER, x - 9),
                row * width + Math.min(width - BORDER, x + 10));
    }
  }
  return results;
}

async function inspect({pixels, width, height}) {
  if (width < PATCH || height < PATCH) return [];
  const [detector, verifier] = await ready;
  const plane = width * height;
  const rgb = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    rgb[i] = pixels[4*i] / 255;
    rgb[plane+i] = pixels[4*i+1] / 255;
    rgb[2*plane+i] = pixels[4*i+2] / 255;
  }
  const {heat} = await detector.run({ image: new ort.Tensor("float32", rgb, [1, 3, height, width]) });
  const candidates = peaks(heat.data, width, height);
  if (!candidates.length) return [];
  const batch = new Float32Array(candidates.length * 3 * PATCH * PATCH);
  candidates.forEach(({x,y}, index) => {
    const left = Math.max(0, Math.min(width-PATCH, x-PATCH/2));
    const top = Math.max(0, Math.min(height-PATCH, y-PATCH/2));
    for (let channel = 0; channel < 3; channel++) {
      for (let row = 0; row < PATCH; row++) {
        const start = channel*plane + (top+row)*width + left;
        batch.set(rgb.subarray(start,start+PATCH), ((index*3+channel)*PATCH+row)*PATCH);
      }
    }
  });
  const {scores} = await verifier.run({
    image: new ort.Tensor("float32", batch, [candidates.length,3,PATCH,PATCH]),
  });
  const found = [];
  candidates.forEach(({x,y,score},index) => {
    const [background,hole,nep] = scores.data.subarray(index*3,index*3+3);
    const conf = 1 / (1 + Math.exp(background-hole) + Math.exp(nep-hole));
    // Lower-ranked peaks need stronger evidence to avoid repeated marks along a rim.
    if (conf < .5 || (found.length && (score < 3.4 || conf < .8))) return;
    const box = [(x-7)/width,(y-7)/height,(x+7)/width,(y+7)/height];
    found.push({cls:0, conf, box, pinhole:true});
  });
  return found;
}

let queue = Promise.resolve();
onmessage = ({data}) => {
  queue = queue.then(async () => {
    try { postMessage({id:data.id, boxes:await inspect(data)}); }
    catch (error) { postMessage({id:data.id, error:String(error)}); }
  });
};
