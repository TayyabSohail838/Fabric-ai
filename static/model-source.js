// Local app.py serves exports directly. Hosted builds use only files selected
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
    const dialog = document.getElementById("private-models");
    const input = document.getElementById("model-files");
    const error = document.getElementById("model-error");
    dialog.oncancel = event => event.preventDefault();
    document.getElementById("select-models").onclick = () => input.click();
    dialog.showModal();
    await new Promise(done => {
      input.onchange = () => {
        const files = new Map(Array.from(input.files, file => [file.name, file]));
        input.value = "";
        const missing = required.filter(name => !files.get(name)?.size);
        if (missing.length) {
          error.textContent = "Select the complete set together. Missing or empty files include " + missing.join(", ");
          error.hidden = false;
          return;
        }
        urls = {};
        for (const name of [...required, "fabric_yolo_holes.onnx"]) {
          if (files.get(name)?.size) urls[name] = URL.createObjectURL(files.get(name));
        }
        input.onchange = null;
        dialog.close();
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
  return {select, source, startWorker};
})();
