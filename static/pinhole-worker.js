/* High-resolution pinhole proposals confirmed by the greige classifier. */
"use strict";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const LONG_EDGE = 768, BORDER = 8, SIDE = 224;
const MIN_HEAT = 0.8, MIN_CROP = 0.85;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const heatCanvas = new OffscreenCanvas(1, 1);
const heatCtx = heatCanvas.getContext("2d", { willReadFrequently: true });
const cropCtx = new OffscreenCanvas(SIDE, SIDE).getContext("2d", { willReadFrequently: true });

const ready = (async () => {
  importScripts(ORT + "ort.min.js");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const detector = await ort.InferenceSession.create("pinhole_camera.onnx?v=1", options);
  const verifier = await ort.InferenceSession.create("greige_holes_20261229.onnx?v=1", options);
  return [detector, verifier];
})();
ready.then(() => postMessage({ ready: true }), error => postMessage({ error: String(error) }));

function readRgb(ctx, width, height, output, offset, normalize) {
  const pixels = ctx.getImageData(0, 0, width, height).data;
  const plane = width * height;
  for (let channel = 0; channel < 3; channel++) {
    const mean = normalize ? MEAN[channel] : 0;
    const deviation = normalize ? STD[channel] : 1;
    for (let i = 0; i < plane; i++) {
      output[offset + channel * plane + i] = (pixels[i * 4 + channel] / 255 - mean) / deviation;
    }
  }
}

function peaks(heat, width, height) {
  const results = [];
  for (let i = 0; i < 8; i++) {
    let best = 0, score = 0;
    for (let y = BORDER; y < height - BORDER; y++) {
      for (let x = BORDER; x < width - BORDER; x++) {
        const index = y * width + x;
        if (heat[index] > score) { best = index; score = heat[index]; }
      }
    }
    const probability = 1 / (1 + Math.exp(-score));
    if (probability < MIN_HEAT) break;
    const x = best % width, y = Math.floor(best / width);
    results.push({ x: x / width, y: y / height, heat: probability });
    for (let row = Math.max(BORDER, y - 9); row < Math.min(height - BORDER, y + 10); row++) {
      heat.fill(-Infinity, row * width + Math.max(BORDER, x - 9),
                row * width + Math.min(width - BORDER, x + 10));
    }
  }
  return results;
}

async function inspect(bitmap, detector, verifier) {
  const scale = Math.min(1, LONG_EDGE / Math.max(bitmap.width, bitmap.height));
  const width = Math.round(bitmap.width * scale), height = Math.round(bitmap.height * scale);
  if (width <= BORDER * 2 || height <= BORDER * 2) return null;
  heatCanvas.width = width;
  heatCanvas.height = height;
  heatCtx.imageSmoothingQuality = "high";
  heatCtx.drawImage(bitmap, 0, 0, width, height);
  const rgb = new Float32Array(3 * width * height);
  readRgb(heatCtx, width, height, rgb, 0, false);
  const { heat } = await detector.run({ image: new ort.Tensor("float32", rgb, [1, 3, height, width]) });
  const candidates = peaks(heat.data, width, height);
  if (!candidates.length) return null;

  const side = Math.max(1, Math.round(Math.min(bitmap.width, bitmap.height) * .23));
  const batch = new Float32Array(candidates.length * 3 * SIDE * SIDE);
  candidates.forEach(({ x, y }, index) => {
    const left = Math.round(Math.max(0, Math.min(bitmap.width - side, x * bitmap.width - side / 2)));
    const top = Math.round(Math.max(0, Math.min(bitmap.height - side, y * bitmap.height - side / 2)));
    cropCtx.drawImage(bitmap, left, top, side, side, 0, 0, SIDE, SIDE);
    readRgb(cropCtx, SIDE, SIDE, batch, index * 3 * SIDE * SIDE, true);
  });
  const result = await verifier.run({
    [verifier.inputNames[0]]: new ort.Tensor("float32", batch, [candidates.length, 3, SIDE, SIDE]),
  });
  const logits = result[verifier.outputNames[0]].data;
  if (logits.length !== candidates.length * 16) throw new Error("Unexpected greige output shape");
  let found = null, best = 0;
  candidates.forEach((candidate, index) => {
    const scores = logits.subarray(index * 16, (index + 1) * 16);
    const max = Math.max(...scores);
    const total = scores.reduce((sum, value) => sum + Math.exp(value - max), 0);
    const crop = Math.exp(scores[1] - max) / total;
    const rank = candidate.heat * crop;
    if (crop >= MIN_CROP && rank > best) { best = rank; found = candidate; }
  });
  return found;
}

onmessage = async ({ data: { id, bitmap } }) => {
  try {
    const sessions = await ready;
    postMessage({ id, found: await inspect(bitmap, ...sessions) });
  } catch (error) {
    postMessage({ error: String(error) });
  } finally {
    bitmap.close();
  }
};
