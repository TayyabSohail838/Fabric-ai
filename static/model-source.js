// Local and public builds serve exports directly. Private builds use only files selected
// for this tab. Worker URL fragments stay in the browser, outside HTTP requests.
"use strict";
const inspectionModels = (() => {
  const worker = typeof document === "undefined";
  let urls = worker && self.location.hash
    ? JSON.parse(decodeURIComponent(self.location.hash.slice(1))) : null;

  async function select() {
    if (!document.documentElement.hasAttribute("data-private-models")) return;
    const required = ["fabric_model", "fabric_yolo", "fabric_yolo_multi", "spot_review",
      "greige_16", "greige_holes_20261229", "greige_img7289_50", "greige_yolo_13",
      "pinhole_camera", "pinhole_peak"].map(name => name + ".onnx");
    const panel = document.getElementById("private-models");
    const names = [...required, "fabric_yolo_holes.onnx"];
    const files = new Map();
    const input = document.getElementById("model-files");
    const error = document.getElementById("model-error");
    document.getElementById("select-models").onclick = () => input.click();
    panel.hidden = false;
    await new Promise(done => {
      input.onchange = () => {
        for (const file of input.files) {
          if (names.includes(file.name) && file.size) files.set(file.name, file);
        }
        input.value = "";
        const missing = required.filter(name => !files.get(name)?.size);
        if (missing.length) {
          error.textContent = (required.length - missing.length) + " of " + required.length +
            " required files selected. Add the remaining files. Missing or empty files include " + missing.join(", ");
          error.hidden = false;
          return;
        }
        urls = {};
        for (const name of names) {
          if (files.get(name)?.size) urls[name] = URL.createObjectURL(files.get(name));
        }
        input.onchange = null;
        panel.hidden = true;
        done();
      };
    });
  }

  function source(path) {
    if (!urls) return path;
    const name = path.split("?")[0];
    if (!urls[name]) throw new Error("Missing local model " + name);
    return urls[name];
  }

  function startWorker(path) {
    return new Worker(urls ? path + "#" + encodeURIComponent(JSON.stringify(urls)) : path);
  }
  function clear() {
    for (const url of Object.values(urls || {})) URL.revokeObjectURL(url);
    urls = null;
  }
  return {select, source, startWorker, clear};
})();
