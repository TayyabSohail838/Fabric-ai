/* Experimental greige classifier. The main verdict does not read these scores. */
"use strict";
importScripts("model-source.js?v=1");
const SIDE = 224, PLANE = SIDE * SIDE;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const MODELS = new Map([
  ["holes", "greige_holes_20261229.onnx?v=1"],
  ["original", "greige_16.onnx?v=1"],
  ["img7289", "greige_img7289_50.onnx?v=1"],
]);
const ready = (async () => {
  importScripts(ORT + "ort.min.js");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  const variant = new URL(self.location.href).searchParams.get("model");
  const model = MODELS.get(variant) ?? MODELS.get("original");
  return ort.InferenceSession.create(inspectionModels.source(model), {
    executionProviders: ["wasm"], graphOptimizationLevel: "all",
  });
})();
ready.then(() => postMessage({ ready: true }), error => postMessage({ failed: String(error) }));
onmessage = async ({ data }) => {
  try {
    const session = await ready;
    const pixels = data.pixels;
    if (pixels.length !== 4 * PLANE) throw new Error("Unexpected image size");
    const input = new Float32Array(3 * PLANE);
    for (let i = 0, p = 0; i < PLANE; i++, p += 4) {
      input[i] = (pixels[p] / 255 - MEAN[0]) / STD[0];
      input[PLANE + i] = (pixels[p + 1] / 255 - MEAN[1]) / STD[1];
      input[2 * PLANE + i] = (pixels[p + 2] / 255 - MEAN[2]) / STD[2];
    }
    const result = await session.run({
      [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIDE, SIDE]),
    });
    const logits = result[session.outputNames[0]].data;
    if (logits.length !== 16) throw new Error("Greige model must return 16 scores");
    const max = Math.max(...logits);
    const powers = Array.from(logits, value => Math.exp(value - max));
    const total = powers.reduce((sum, value) => sum + value, 0);
    postMessage({ id: data.id, probs: powers.map(value => value / total) });
  } catch (error) {
    postMessage({ id: data.id, error: String(error) });
  }
};
