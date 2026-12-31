/* Fabric inspection - camera capture, live scanning, readout.
   The six-class model decides the verdict; a separate greige model scores
   experimental rows, and YOLO draws boxes. Live frames stay on this device. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const hosted = document.documentElement.hasAttribute("data-hosted");
  const privateModels = document.documentElement.hasAttribute("data-private-models");

  const feed = $("feed");
  const viewport = $("viewport");
  const aperture = $("aperture");
  const tileGrid = $("tile-grid");
  const note = $("viewport-note");
  const freeze = $("freeze");
  const held = $("held");
  const heldCtx = held.getContext("2d");

  const btnLive = $("btn-live");
  const btnLiveText = $("btn-live-text");
  const btnCapture = $("btn-capture");
  const btnOpenImage = $("btn-open-image");
  const imageFile = $("image-file");
  const openedImage = $("opened-image");
  const btnUseCamera = $("btn-use-camera");
  const btnExport = $("btn-export");
  const btnClear = $("btn-clear");
  const optGrid = $("opt-grid");
  const optTta = $("opt-tta");
  const optFull = $("opt-full");
  const optBoxes = $("opt-boxes");
  const optPinhole = $("opt-pinhole");
  const boxLayer = $("box-layer");
  const extraBoxLayer = $("greige-box-layer");
  const optThreshold = $("opt-threshold");
  const optTruth = $("opt-truth");
  const thresholdOut = $("threshold-out");
  const cameraSelect = $("camera-select");

  const verdict = $("verdict");
  const vEyebrow = $("verdict-eyebrow");
  const vLabel = $("verdict-label");
  const vHint = $("verdict-hint");
  const vFill = $("verdict-fill");
  const vConf = $("verdict-conf");
  const vRaw = $("verdict-raw");
  const barsEl = $("bars");
  const logStrip = $("log-strip");
  const logEmpty = $("log-empty");
  const cloudWarn = $("cloud-warn");

  const signal = $("signal");
  const stopPanel = $("stop");
  const stopOn = $("stop-on");
  const stopLimit = $("stop-limit");
  const stopHold = $("stop-hold");
  const holdField = $("stop-hold-field");
  const holdList = $("stop-hold-list");
  const btnStopTest = $("btn-stop-test");
  const stopClassOptions = $("stop-class-options");
  const btnStopSelectAll = $("btn-stop-select-all");

  // Raw class order is fixed by training - must match app.py.
  const CLASSES = [
    { name: "defect_free", label: "Clean", hint: "No defect in the aperture.", clean: true },
    { name: "hole", label: "Hole", hint: "Broken ends or picks - a gap in the weave." },
    { name: "horizontal", label: "Weft bar", hint: "A band running across the weft." },
    { name: "lines", label: "Streaks", hint: "Irregular streaking over the surface." },
    { name: "stain", label: "Stain", hint: "Discolouration or soil on the face." },
    { name: "verticle", label: "Warp line", hint: "A line running along the warp." },
  ];
  const ADDITIONAL_CLASSES = [
    "broken_end", "broken_pick", "slub", "knot", "oil_stain",
    "double_weft", "foreign_fibre", "reed_mark", "snag", "neps",
    "float", "thin_place", "crease_mark",
  ];
  // Exact output order from the separate experimental checkpoint.
  const GREIGE_CLASSES = [
    "defect_free", "hole", "broken_end", "broken_pick", "slub", "knot",
    "oil_stain", "double_weft", "foreign_fibre", "weft_bar", "reed_mark",
    "snag", "neps", "float", "thin_place", "crease_mark",
  ];
  const CLEAN = 0;
  const defectLabel = name => name.replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
  const mainAlarmClasses = CLASSES.map(c => c.clean ? null : c.name);
  // The main model already handles Hole and Weft bar.
  const extraAlarmClasses = GREIGE_CLASSES.map(name => ADDITIONAL_CLASSES.includes(name) ? name : null);
  CLASSES.forEach((c) => optTruth.add(new Option(c.label, c.name)));
  const alarmClassInputs = [
    ...CLASSES.filter(c => !c.clean),
    ...ADDITIONAL_CLASSES.map(name => ({ name, label: defectLabel(name) })),
  ].map(({ name, label }) => {
    const option = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = name;
    input.checked = true;
    option.append(input, label);
    stopClassOptions.append(option);
    return input;
  });
  const alarmClassNames = new Set();
  const MODEL_NAME = "mobilenet-v3"; // stamped on cloud rows; keep in step with the masthead
  const SIDE = 224;
  const PIXELS = SIDE * SIDE;
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];

  const APERTURE_FRACTION = 0.68; // of the shorter side of the viewport
  const SMOOTHING = 0.4;          // EMA weight on the newest live frame
  const STOP_MIN_READINGS = 3;    // auto-stop needs this many in a row, however slow the device
  const TEST_ALARM_MS = 6000;
  const MIN_GAP_MS = 33;          // no point scanning faster than the camera delivers

  let session = null;
  let stream = null;
  let imageUrl = null;
  let imageGeneration = 0;
  let imageScan = 0;
  let currentDeviceId = null;
  let lostDeviceId = null; // set while waiting for a disconnected camera
  let cameraStarting = false;
  let scanReady = false;
  let recheckCameras = false; // cameras changed while one was being opened
  let noteTimer = null;
  let rebuilding = false;
  let live = false;
  let busy = false;
  let smoothed = null;
  let timer = null;
  let alarm = null;        // active test or defect alarm
  let alarmTimer = null;
  const mainWatch = { since: null, count: 0, score: undefined };
  const extraWatch = { since: null, count: 0, score: undefined };
  let alarmWatchVersion = 0;
  let roundTrips = [];
  const shots = [];
  let unsaved = 0; // captures not fully saved online since the last Clear

  // One scratch canvas per job so the tile loop never fights the thumbnail.
  const work = document.createElement("canvas");
  work.width = work.height = SIDE;
  const workCtx = work.getContext("2d", { willReadFrequently: true });
  const thumbCanvas = document.createElement("canvas");
  thumbCanvas.width = thumbCanvas.height = 256;
  const thumbCtx = thumbCanvas.getContext("2d");

  /* ── Model ──────────────────────────────────────────────────── */

  async function loadModel() {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.simd = true;
    // Threads need cross-origin isolation; without those headers this must stay 1.
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 1)
      : 1;

    const open = (ep) =>
      ort.InferenceSession.create(inspectionModels.source("fabric_model.onnx?v=3"), {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
      });

    if ("gpu" in navigator) {
      try {
        return { session: await open("webgpu"), backend: "GPU" };
      } catch {
        /* fall through to wasm */
      }
    }
    const threads = ort.env.wasm.numThreads;
    return { session: await open("wasm"), backend: threads > 1 ? `CPU ×${threads}` : "CPU" };
  }

  // Estimate exposure from the fabric only, ignoring letterbox bars and rare
  // highlights. Limit gain in deep shadow so sensor noise isn't amplified endlessly.
  function exposure(data, stride, x = 0, y = 0, w = stride, h = data.length / 4 / stride) {
    const bins = new Uint32Array(256);
    let count = 0;
    const step = Math.max(1, Math.floor(Math.max(w, h) / 64));
    for (let row = y; row < y + h; row += step) {
      for (let col = x; col < x + w; col += step) {
        const i = 4 * (row * stride + col);
        bins[Math.max(data[i], data[i+1], data[i+2])]++;
        count++;
      }
    }
    let level = 255, remaining = count * .05;
    while (level > 0 && (remaining -= bins[level]) > 0) level--;
    if (level >= 120) return null;
    let shadow = 0;
    remaining = count * .10;
    while (shadow < 255 && (remaining -= bins[shadow]) > 0) shadow++;
    const gain = Math.min(3.5, 1 + (120 - level) / Math.max(1, level) * 1.5);
    const lut = new Uint8ClampedArray(256);
    for (let v = 0; v < lut.length; v++) lut[v] = v * gain;
    return {level, lut, highContrast: shadow < .30 * level};
  }

  // Correct only the temporary inference input. Keep original captures intact.
  function adjust(data, light, stride, pad) {
    if (!light) return data;
    const {lut} = light;
    const rows = pad ? pad.h : 1;
    const length = pad ? pad.w * 4 : data.length;
    for (let row = 0; row < rows; row++) {
      const start = pad ? 4 * ((row + pad.y) * stride + pad.x) : 0;
      for (let p = start; p < start + length; p += 4) {
        data[p] = lut[data[p]];
        data[p+1] = lut[data[p+1]];
        data[p+2] = lut[data[p+2]];
      }
    }
    return data;
  }

  function readInto(buffer, offset, light = null) {
    const { data } = workCtx.getImageData(0, 0, SIDE, SIDE);
    if (light === "auto") light = exposure(data, SIDE);
    // The main classifier already handles dark, evenly woven cloth. Limit
    // normalization to deep shadows against brighter parts of the frame.
    if (light?.highContrast) adjust(data, light);
    const r = offset, g = offset + PIXELS, b = offset + 2 * PIXELS;
    for (let i = 0; i < PIXELS; i++) {
      const p = i * 4;
      buffer[r + i] = (data[p] / 255 - MEAN[0]) / STD[0];
      buffer[g + i] = (data[p + 1] / 255 - MEAN[1]) / STD[1];
      buffer[b + i] = (data[p + 2] / 255 - MEAN[2]) / STD[2];
    }
    return light;
  }

  // Mirror one image in place. Flipping the tensor is exact and cheaper than
  // re-drawing the frame through a transformed canvas.
  function mirror(src, offset, axis) {
    const out = new Float32Array(3 * PIXELS);
    for (let c = 0; c < 3; c++) {
      const base = offset + c * PIXELS;
      const dst = c * PIXELS;
      for (let y = 0; y < SIDE; y++) {
        const sy = axis === "v" ? SIDE - 1 - y : y;
        for (let x = 0; x < SIDE; x++) {
          const sx = axis === "h" ? SIDE - 1 - x : x;
          out[dst + y * SIDE + x] = src[base + sy * SIDE + sx];
        }
      }
    }
    return out;
  }

  function softmax(logits, offset) {
    let max = -Infinity;
    for (let i = 0; i < CLASSES.length; i++) max = Math.max(max, logits[offset + i]);
    let sum = 0;
    const out = new Array(CLASSES.length);
    for (let i = 0; i < CLASSES.length; i++) {
      out[i] = Math.exp(logits[offset + i] - max);
      sum += out[i];
    }
    return out.map((p) => p / sum);
  }

  async function runBatch(buffer, count) {
    const tensor = new ort.Tensor("float32", buffer, [count, 3, SIDE, SIDE]);
    const out = await session.run({ input: tensor });
    return out.logits.data;
  }

  /* ── Class bars ─────────────────────────────────────────────── */

  function buildBars() {
    barsEl.innerHTML = "";
    CLASSES.forEach((c, i) => {
      const li = document.createElement("li");
      li.className = "bar";
      li.dataset.clean = c.clean ? "1" : "0";
      li.innerHTML =
        `<span class="bar__name"></span><span class="bar__val">0.0%</span>` +
        `<span class="bar__track"><span class="bar__fill"></span></span>`;
      li.querySelector(".bar__name").textContent = c.label;
      li.title = `${c.hint}  (${c.name})`;
      li.id = "bar-" + i;
      barsEl.appendChild(li);
    });
    const picker = document.createElement("li");
    picker.className = "bar--unscored-start";
    picker.innerHTML = '<select id="greige-model" aria-label="Experimental greige model">' +
      '<option value="holes">Greige · Hole retraining (Dec 29)</option>' +
      '<option value="original">Greige · Original</option>' +
      '<option value="img7289">Greige · IMG_7289 (50 per defect)</option></select>';
    barsEl.appendChild(picker);
    $("greige-model").addEventListener("change", greige.start);
    GREIGE_CLASSES.forEach(name => {
      const li = document.createElement("li");
      li.className = "bar bar--unscored";
      li.innerHTML = '<span class="bar__name"></span><span class="bar__val">Waiting</span>' +
        '<span class="bar__track"><span class="bar__fill"></span></span>';
      li.querySelector(".bar__name").textContent = name === "defect_free" ? "Clean" : defectLabel(name);
      li.dataset.clean = name === "defect_free" ? "1" : "0";
      li.title = ADDITIONAL_CLASSES.includes(name)
        ? "Experimental greige score used for this Auto-stop class"
        : "Experimental greige score";
      li.id = "greige-" + name;
      barsEl.appendChild(li);
    });
  }

  function paintBars(probs, leadIndex) {
    probs.forEach((p, i) => {
      const li = $("bar-" + i);
      if (!li) return;
      li.dataset.lead = i === leadIndex ? "1" : "0";
      li.querySelector(".bar__val").textContent = (p * 100).toFixed(1) + "%";
      li.querySelector(".bar__fill").style.width = (p * 100).toFixed(1) + "%";
    });
  }

  // A separate worker keeps the experimental classifier off the verdict path.
  const greige = (() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = SIDE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const alarmFrame = document.createElement("canvas");
    const alarmCtx = alarmFrame.getContext("2d");
    let worker = null, ready = false, busy = false, id = 0;
    let alarmReading = null;
    let alarmStatus = "Additional alarm classes are waiting for the greige model.";

    function showAlarmStatus() {
      const note = $("stop-extra-status");
      note.hidden = !alarmStatus || !ADDITIONAL_CLASSES.some(name => alarmClassNames.has(name));
      note.textContent = alarmStatus;
    }

    function status(value) {
      GREIGE_CLASSES.forEach(name => {
        const row = $("greige-" + name);
        row.querySelector(".bar__val").textContent = value;
        row.querySelector(".bar__fill").style.width = "0%";
      });
    }
    function fail(error) {
      console.warn("[greige] Experimental model unavailable:", error);
      if (worker) worker.terminate();
      worker = null; ready = false; busy = false;
      status("Unavailable");
      resetWatch(extraWatch);
      alarmStatus = "Additional alarm classes are unavailable because the greige model failed to load or run.";
      showAlarmStatus();
      showStop();
      $("greige-status").textContent = "Experimental scores unavailable. Main inspection still works.";
    }
    function start() {
      if (worker) worker.terminate();
      worker = null;
      ready = busy = false;
      id++;
      resetWatch(extraWatch);
      alarmStatus = "Additional alarm classes are waiting for the greige model.";
      showAlarmStatus();
      showStop();
      status("Loading");
      $("greige-status").textContent = "Loading experimental model…";
      const variant = $("greige-model").value;
      try {
        const active = inspectionModels.startWorker("greige-worker.js?v=4&model=" + variant);
        worker = active;
        worker.onerror = event => {
          if (worker === active) fail(event.message || "worker error");
        };
        worker.onmessage = ({ data }) => {
          if (worker !== active) return;
          if (data.failed || data.error) return fail(data.failed || data.error);
          if (data.ready) {
            ready = true;
            status("Waiting");
            alarmStatus = "";
            showAlarmStatus();
            $("greige-status").textContent = "Experimental model ready. It scores the additional Auto-stop classes.";
            if (imageUrl) watch();
            return;
          }
          if (data.id !== id) {
            busy = false;
            if (imageUrl) watch();
            return;
          }
          busy = false;
          GREIGE_CLASSES.forEach((name, index) => {
            const row = $("greige-" + name);
            const p = data.probs[index];
            row.querySelector(".bar__val").textContent = (p * 100).toFixed(1) + "%";
            row.querySelector(".bar__fill").style.width = (p * 100).toFixed(1) + "%";
          });
          if (live && alarmReading?.version === alarmWatchVersion) {
            watchScore(data.probs, alarmReading.at, extraAlarmClasses, extraWatch, alarmFrame);
          }
        };
      } catch (error) { fail(error); }
    }
    function watch(at) {
      if (!ready || busy || !sourceReady()) return;
      const { src } = geometry();
      if (!src) return;
      alarmReading = null;
      let image = picture();
      if (at !== undefined && stopOn.checked && ADDITIONAL_CLASSES.some(name => alarmClassNames.has(name))) {
        if (keepFrame(alarmFrame, alarmCtx)) {
          image = alarmFrame;
          alarmReading = { at, version: alarmWatchVersion };
        }
      }
      ctx.drawImage(image, src.sx, src.sy, src.sw, src.sh, 0, 0, SIDE, SIDE);
      const pixels = ctx.getImageData(0, 0, SIDE, SIDE).data;
      busy = true;
      try { worker.postMessage({ id: ++id, pixels }, [pixels.buffer]); }
      catch (error) { fail(error); }
    }
    function reset() {
      id++;
      alarmReading = null;
      resetWatch(extraWatch);
      status(!worker ? "Unavailable" : ready ? "Waiting" : "Loading");
    }
    return { start, watch, reset, showAlarmStatus };
  })();

  /* ── Verdict ────────────────────────────────────────────────── */

  const threshold = () => Number(optThreshold.value) / 100;

  function worstDefect(probs) {
    let worst = -1;
    probs.forEach((p, i) => {
      if (i !== CLEAN && (worst < 0 || p > probs[worst])) worst = i;
    });
    return worst;
  }

  // The one place a verdict is decided. The screen, log, CSV and cloud rows
  // all use it, so "Not sure" can never be recorded as a pass.
  function judge(probs, t) {
    const defectProb = 1 - probs[CLEAN];
    if (defectProb >= t) return "defect";
    if (probs[CLEAN] >= t) return "pass";
    return "uncertain";
  }

  function render(probs) {
    const defectProb = 1 - probs[CLEAN];
    const result = judge(probs, threshold());
    const worst = worstDefect(probs);

    let state, eyebrow, label, hint, meter, conf, raw;
    if (result === "defect") {
      state = "defect";
      eyebrow = "Defect";
      label = CLASSES[worst].label;
      hint = CLASSES[worst].hint;
      meter = conf = defectProb;
      raw = CLASSES[worst].name;
    } else if (result === "pass") {
      state = "clean";
      eyebrow = "Pass";
      label = "Clean";
      hint = "No defect in the aperture. Move the cloth to inspect the next section.";
      meter = conf = probs[CLEAN];
      raw = CLASSES[CLEAN].name;
    } else {
      state = "uncertain";
      eyebrow = "Not sure";
      label = "Hold steady";
      hint = `Closest call is ${CLASSES[worst].label} at ${(defectProb * 100).toFixed(0)}%. ` +
             `Fill the aperture with cloth and hold still, or lower how sure the AI must be.`;
      meter = conf = defectProb;
      raw = "not sure enough";
    }

    verdict.dataset.state = state;
    aperture.dataset.state = state === "defect" ? "defect" : live ? "live" : state;
    vEyebrow.textContent = eyebrow;
    vLabel.textContent = label;
    vHint.textContent = hint;
    vFill.style.width = (meter * 100).toFixed(1) + "%";
    vConf.textContent = (conf * 100).toFixed(1) + "%";
    vRaw.textContent = raw;

    let lead = 0;
    probs.forEach((p, i) => { if (p > probs[lead]) lead = i; });
    paintBars(probs, lead);
  }

  function paintTiles(tiles) {
    if (!tiles) return;
    const t = threshold();
    // Tint every tile that reads defective, but name only the worst one -
    // nine identical labels say less than one.
    let worstTile = -1;
    tiles.forEach((tile, i) => {
      if (tile.defect >= t && (worstTile < 0 || tile.defect > tiles[worstTile].defect)) worstTile = i;
    });
    tiles.forEach((tile, i) => {
      const cell = tileGrid.children[i];
      if (!cell) return;
      const hit = tile.defect >= t;
      const weight = Math.max(0, Math.min(1, (tile.defect - 0.25) / 0.75));
      cell.style.backgroundColor = hit
        ? `rgba(168,51,31,${(0.18 + weight * 0.34).toFixed(2)})`
        : "transparent";
      cell.dataset.hit = hit ? "1" : "0";
      cell.firstChild.textContent = i === worstTile ? CLASSES[tile.top].label : "";
    });
  }

  function buildTiles() {
    tileGrid.innerHTML = "";
    for (let i = 0; i < 9; i++) {
      const cell = document.createElement("div");
      cell.className = "tile";
      cell.appendChild(document.createElement("span"));
      tileGrid.appendChild(cell);
    }
  }

  /* ── Aperture geometry ──────────────────────────────────────── */

  // What's on screen: the camera or, during an alarm, the held frame. Captures
  // read from here too, so they save what the operator sees.
  const showingHeld = () => !!alarm && !alarm.test;
  const picture = () => (showingHeld() ? held : imageUrl ? openedImage : feed);
  const sourceReady = () => !!imageUrl || cameraLive();

  // Where the reticle sits on screen, and which source pixels that is.
  function geometry() {
    const W = viewport.clientWidth;
    const H = viewport.clientHeight;
    const vw = showingHeld() ? held.width : imageUrl ? openedImage.naturalWidth : feed.videoWidth;
    const vh = showingHeld() ? held.height : imageUrl ? openedImage.naturalHeight : feed.videoHeight;

    // Video, held frames and still images all use object-fit: contain.
    // The visible reticle and model inputs both exclude letterboxing.
    if (vw && vh && W && H) {
      const scale = Math.min(W / vw, H / vh);
      const side = Math.round(Math.min(vw, vh) * APERTURE_FRACTION);
      const sw = optFull.checked ? vw : side, sh = optFull.checked ? vh : side;
      const w = sw * scale, h = sh * scale;
      return {
        box: { left: (W - w) / 2, top: (H - h) / 2, w, h },
        src: { sx: (vw - sw) / 2, sy: (vh - sh) / 2, sw, sh },
      };
    }
    return { box: {left:0, top:0, w:W, h:H}, src:null };
  }

  function placeAperture() {
    const hasVideo = !imageUrl && feed.videoWidth > 0 && feed.videoHeight > 0 && cameraLive();
    if (hasVideo) {
      const ratio = feed.videoWidth + " / " + feed.videoHeight;
      if (viewport.style.aspectRatio !== ratio) viewport.style.aspectRatio = ratio;
    } else if (viewport.style.aspectRatio) {
      viewport.style.removeProperty("aspect-ratio");
    }
    const { box } = geometry();
    aperture.style.left = box.left + "px";
    aperture.style.top = box.top + "px";
    aperture.style.width = box.w + "px";
    aperture.style.height = box.h + "px";
    aperture.style.setProperty("--side", box.h + "px");
  }

  /* ── Inference on the current frame ─────────────────────────── */

  // After a disconnect the <video> keeps its last frame, so check the track.
  const cameraLive = () => !!stream && stream.getVideoTracks()[0]?.readyState === "live";


  async function scan({ tta, grid, image = picture() }) {
    const { src } = geometry();
    if (!src || !session || !sourceReady()) return null;
    const source = imageUrl || stream;

    const started = performance.now();
    const views = 1 + (tta ? 2 : 0) + (grid ? 9 : 0);
    const buffer = new Float32Array(views * 3 * PIXELS);

    workCtx.drawImage(image, src.sx, src.sy, src.sw, src.sh, 0, 0, SIDE, SIDE);
    const light = readInto(buffer, 0, "auto");
    const warning = $("lighting-note");
    const message = !light ? "" : light.level < 35
      ? "Very dark. Add light and check the cloth again. Small holes may be missed."
      : "Low light correction active. Use even lighting for small holes.";
    if (warning.textContent !== message) {
      warning.textContent = message;
      warning.hidden = !message;
    }

    let cursor = 3 * PIXELS;
    if (tta) {
      buffer.set(mirror(buffer, 0, "h"), cursor); cursor += 3 * PIXELS;
      buffer.set(mirror(buffer, 0, "v"), cursor); cursor += 3 * PIXELS;
    }
    if (grid) {
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          workCtx.drawImage(
            image,
            src.sx + (c * src.sw) / 3, src.sy + (r * src.sh) / 3, src.sw / 3, src.sh / 3,
            0, 0, SIDE, SIDE
          );
          readInto(buffer, cursor, light);
          cursor += 3 * PIXELS;
        }
      }
    }

    const logits = await runBatch(buffer, views);
    // The camera went away or was switched meanwhile: drop the result.
    if ((imageUrl || stream) !== source || !sourceReady()) return null;

    // The verdict averages its mirrors; tiles only need to say where.
    let probs = softmax(logits, 0);
    if (tta) {
      const a = softmax(logits, CLASSES.length);
      const b = softmax(logits, 2 * CLASSES.length);
      probs = probs.map((p, i) => (p + a[i] + b[i]) / 3);
    }

    let tiles = null;
    if (grid) {
      const base = (1 + (tta ? 2 : 0)) * CLASSES.length;
      tiles = [];
      for (let i = 0; i < 9; i++) {
        const p = softmax(logits, base + i * CLASSES.length);
        tiles.push({ probs: p, defect: 1 - p[CLEAN], top: worstDefect(p) });
      }
    }
    return { probs, tiles, ms: performance.now() - started };
  }

  // Both detectors receive the same pixels, including when a live frame changes mid-scan.
  function createBoxDetector(workerUrl, names, experimental = false, pinhole = false) {
    let worker = null, id = 0;
    const waiting = new Map();
    function fail(error) {
      console.warn(experimental ? "[greige boxes] Off:" : "[boxes] Off:", error);
      if (worker) worker.terminate();
      worker = null;
      waiting.forEach(resolve => resolve(null));
      waiting.clear();

      if (pinhole) $("pinhole-status").textContent = "Pinhole review unavailable. Toggle it to retry.";
      else if (experimental) $("greige-boxes-status").textContent = "Extra defect boxes unavailable.";
    }
    function paint(layer, found, named) {
      layer.dataset.count = String(found.length);
      layer.replaceChildren(...found.map(({ cls, conf, box: [x0, y0, x1, y1], pinhole }) => {
        const el = document.createElement("div");
        el.className = experimental ? "box box--experimental" : "box";
        if (pinhole) el.style.borderStyle = "dashed";
        el.style.left = x0 * 100 + "%";
        el.style.top = y0 * 100 + "%";
        el.style.width = (x1 - x0) * 100 + "%";
        el.style.height = (y1 - y0) * 100 + "%";
        if (named) {
          const tag = document.createElement("span");
          tag.textContent = `${names[cls]} ${Math.round(conf * 100)}%`;
          if (y0 < 0.06) tag.dataset.inside = "1";
          if (x0 > 0.7) tag.dataset.right = "1";
          el.appendChild(tag);
        }
        return el;
      }));
    }
    function start() {
      if (worker) return;
      try {
        worker = inspectionModels.startWorker(workerUrl);
        worker.onerror = event => fail(event.message || "worker error");
        worker.onmessage = ({ data }) => {
          if (data.failed || data.error) return fail(data.failed || data.error);
          if (data.ready) {
            if (experimental) $("greige-boxes-status").textContent = "Blue boxes show extra defects (experimental).";
            return;
          }
          if (waiting.has(data.id)) {
            waiting.get(data.id)(data.boxes);
            waiting.delete(data.id);
          }
        };
      } catch (error) { fail(error); }
    }

    function detect(pixels, metadata) {
      if (!worker) return Promise.resolve(null);
      const mine = ++id;
      return new Promise(resolve => {
        waiting.set(mine, resolve);
        try { worker.postMessage({ id: mine, pixels, ...metadata }, [pixels.buffer]); }
        catch (error) { fail(error); }
      });
    }
    return { start, detect, paint };
  }
  const boxes = createBoxDetector("yolo-worker.js?v=5", CLASSES.slice(1).map(c => c.label));
  const extraBoxes = createBoxDetector("greige-yolo-worker.js?v=2", ADDITIONAL_CLASSES.map(defectLabel), true);
  const pinholes = createBoxDetector("pinhole-worker.js?v=3", ["Pinhole"], false, true);

  function resolveSpots(primary, extra, proposals) {
    const pins = proposals?.filter(({box: [a,b,c,d]}) => !primary?.some(({cls,box: [x,y,u,v]}) =>
      cls === 0 && (a+c)/2 >= x-.005 && (a+c)/2 <= u+.005 &&
        (b+d)/2 >= y-.005 && (b+d)/2 <= v+.005));
    if (pins) primary = (primary || []).concat(pins);
    if (!primary || !extra) return { primary, extra, pins };
    const holes = primary.filter(item => item.cls === 0);
    const distinct = extra.filter(({cls, box: [a,b,c,d]}) => {
      if (ADDITIONAL_CLASSES[cls] !== "neps") return true;
      return !holes.some(({box: [x,y,u,v]}) => {
        const overlap = Math.max(0,Math.min(c,u)-Math.max(a,x)) * Math.max(0,Math.min(d,v)-Math.max(b,y));
        return overlap >= .5 * Math.min((c-a)*(d-b), (u-x)*(v-y));
      });
    });
    return { primary, extra: distinct, pins };
  }

  const detectors = (() => {
    const SIZE = 416;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const detail = document.createElement("canvas");
    const detailCtx = detail.getContext("2d", { willReadFrequently: true });
    const pinStatus = $("pinhole-status");
    let view = 0, stillResult = null, busy = false, staleTimer = null;
    let previous = null;
    // Compare against the original detection, never against a drifting sequence
    // of consecutive frames. Check the marked pixels as well as the whole view.
    const sample = document.createElement("canvas");
    sample.width = sample.height = 320;
    const sampleCtx = sample.getContext("2d", { willReadFrequently: true });
    function reference(image, src) {
      if (!src) return null;
      sampleCtx.drawImage(image, src.sx, src.sy, src.sw, src.sh, 0, 0, 320, 320);
      return sampleCtx.getImageData(0, 0, 320, 320).data;
    }
    function matches(a, b, items) {
      if (!a || !b) return false;
      function similar([x,y,u,v], step) {
        let diff = 0, count = 0, changed = 0;
        for (let j = Math.floor(y*320); j < v*320; j += step) {
          for (let i = Math.floor(x*320); i < u*320; i += step) {
            const p = (j*320+i)*4;
            const d = (Math.abs(a[p]-b[p])+Math.abs(a[p+1]-b[p+1])+Math.abs(a[p+2]-b[p+2]))/3;
            diff += d;
            if (d > 24) changed++;
            count++;
          }
        }
        return count && diff/count < 9 && changed/count < .04;
      }
      return similar([0,0,1,1], 5) && items.every(item => similar(item.box, 1));
    }
    function clear() {
      view++;
      previous = null;
      stillResult = null;
      clearTimeout(staleTimer);
      for (const layer of [boxLayer, extraBoxLayer, $("pinhole-layer")]) {
        layer.replaceChildren();
        delete layer.dataset.count;
      }
      $("box-count").hidden = true;
      pinStatus.textContent = "Pinhole review ready.";
    }

    function inspectSpots(image, src) {
      if (!optPinhole.checked) return null;
      // The box detector already sees every source pixel at this size.
      if (optBoxes.checked && Math.max(src.sw,src.sh) <= SIZE) return [];
      const ratio = Math.min(1,768/Math.max(src.sw,src.sh));
      const width = Math.max(1,Math.round(src.sw*ratio));
      const height = Math.max(1,Math.round(src.sh*ratio));
      if (detail.width !== width) detail.width = width;
      if (detail.height !== height) detail.height = height;
      detailCtx.imageSmoothingQuality = "high";
      detailCtx.drawImage(image,src.sx,src.sy,src.sw,src.sh,0,0,width,height);
      const pixels = detailCtx.getImageData(0,0,width,height).data;
      const light = exposure(pixels, width);
      // The peak detector amplifies seams and folds on high-contrast garments.
      // Keep its original pixels there. YOLO still reviews the corrected frame.
      if (!light?.highContrast) adjust(pixels, light);
      return pinholes.detect(pixels,{width,height});
    }

    function detect(image, src, report = false, track = false) {
      const locate = optBoxes.checked || report;
      if ((!locate && !optPinhole.checked) || !src) return Promise.resolve({});
      const cache = image === openedImage && locate === optBoxes.checked;
      if (cache && stillResult) return stillResult;
      const mine = view;
      const pixelsAtScan = track ? reference(image, src) : null;
      const started = performance.now();
      const spots = inspectSpots(image, src);
      let primary, extra;
      if (locate) {
        if (report) { boxes.start(); extraBoxes.start(); }
        const scale = Math.min(SIZE / src.sw, SIZE / src.sh);
        const w = Math.max(1, Math.round(src.sw * scale));
        const h = Math.max(1, Math.round(src.sh * scale));
        const x = Math.floor((SIZE - w) / 2), y = Math.floor((SIZE - h) / 2);
        ctx.fillStyle = "rgb(114,114,114)";
        ctx.fillRect(0, 0, SIZE, SIZE);
        ctx.drawImage(image, src.sx, src.sy, src.sw, src.sh, x, y, w, h);
        const pixels = ctx.getImageData(0, 0, SIZE, SIZE).data;
        const light = exposure(pixels, SIZE, x, y, w, h);
        const pad = { x, y, w, h };
        primary = boxes.detect(adjust(pixels.slice(), light, SIZE, pad), {pad});
        extra = extraBoxes.detect(pixels, {pad});
      }
      const result = Promise.all([primary, extra, spots]).then(results => {
        const found = resolveSpots(...results);
        if (!pixelsAtScan || mine !== view) return found;
        const items = [...(found.primary || []), ...(found.extra || [])];
        if (items.length) {
          previous = { pixels: pixelsAtScan, items, found };
        } else if (previous && (locate ? found.primary && found.extra : found.pins) &&
                   matches(previous.pixels, pixelsAtScan, previous.items)) {
          return { ...previous.found, retained: true, reference: previous.pixels, started };
        } else previous = null;
        return { ...found, reference: pixelsAtScan, started };
      });
      if (cache) stillResult = result;
      return result;
    }

    async function draw(image, pending) {
      const mine = view;
      const result = await (pending || detect(image, geometry().src, false, image === feed));
      const { pins } = result;
      const primary = optBoxes.checked ? result.primary : pins;
      const extra = optBoxes.checked ? result.extra : null;
      if (mine !== view) return;
      if (image === feed && !live) return;
      const items = [...(primary || []), ...(extra || [])];
      const unchanged = () => matches(result.reference, reference(feed, geometry().src), items);
      if (image === feed && items.length && result.reference &&
          (result.retained || performance.now() - result.started > 2500) && !unchanged()) return;
      clearTimeout(staleTimer);
      boxes.paint(boxLayer, primary?.filter(item => !item.pinhole) || [], true);
      extraBoxes.paint(extraBoxLayer, extra || [], true);
      pinholes.paint($("pinhole-layer"), pins || [], true);
      if (optPinhole.checked) {
        pinStatus.textContent = !pins ? "Pinhole review unavailable. Toggle it to retry." :
          pins.length ? "Possible pinhole. Check the dashed marks." : "No pinhole candidate added.";
      }
      const count = primary?.filter(b => b.cls === 0).length || 0;
      const note = $("box-count");
      note.hidden = !items.length;
      note.textContent = (count ? count + (count === 1 ? " hole marked" : " holes marked") :
        items.length + (items.length === 1 ? " location marked" : " locations marked")) +
        (result.retained ? " · Previous detection on unchanged fabric" : "");
      if (image === feed && items.length) {
        const verify = () => {
          if (mine !== view || !live) return;
          if (result.reference && unchanged()) staleTimer = setTimeout(verify, 400);
          else {
            // Don't invalidate the next in-flight scan when the cloth advances.
            previous = null;
            for (const layer of [boxLayer, extraBoxLayer, $("pinhole-layer")]) {
              layer.replaceChildren();
              layer.dataset.count = "0";
            }
            note.hidden = true;
          }
        };
        staleTimer = setTimeout(verify, result.reference ? 400 : 2500);
      }
    }

    async function watch() {
      if (busy || (!optBoxes.checked && !optPinhole.checked)) return;
      busy = true;
      try { await draw(feed); }
      finally { busy = false; }
    }
    function refresh() {
      clear();
      if ((optBoxes.checked || optPinhole.checked) && (showingHeld() || imageUrl)) {
        draw(picture()).catch(error => console.warn("[boxes]", error));
      }
    }
    function change() {
      pinStatus.hidden = !optPinhole.checked;
      if (optPinhole.checked) pinholes.start();
      try { localStorage.setItem("fabric.boxes", optBoxes.checked ? "on" : "off"); } catch {}
      try { localStorage.setItem("fabric.pinhole", optPinhole.checked ? "on" : "off"); } catch {}
      if (optBoxes.checked) {
        boxes.start();
        extraBoxes.start();
        $("greige-boxes-status").textContent = "Blue boxes show extra defects (experimental).";
      } else {
        $("greige-boxes-status").textContent = "Extra defect boxes paused.";
      }
      refresh();
    }
    function boot() {
      try { optBoxes.checked = localStorage.getItem("fabric.boxes") !== "off"; } catch {}
      try { optPinhole.checked = localStorage.getItem("fabric.pinhole") === "on"; } catch {}
      change();
    }
    return { boot, change, clear, detect, refresh, watch, draw };
  })();

  let rollDetecting = false;
  function rollFrame(source) {
    const src = geometry().src;
    if (!fabricRoll.active || !src || (source === "Live" && rollDetecting)) return;
    const image = picture();
    const frame = fabricRoll.snapshot(image, src, source, image === feed);
    if (!frame) return;
    const pending = detectors.detect(image === openedImage ? image : frame.canvas, src, true, source === "Live");
    if (source === "Live") {
      rollDetecting = true;
      const release = () => { rollDetecting = false; };
      pending.then(release, release);
    }
    const checks = { boxes: true, pins: optPinhole.checked };
    return { image: frame.canvas, pending, finish(probs) {
      const verdict = judge(probs, threshold());
      const label = verdict === "pass" ? "Clean" : verdict === "uncertain" ? "Not sure" : CLASSES[worstDefect(probs)].label;
      fabricRoll.add(frame, verdict, label, 1 - probs[CLEAN], pending, checks,
        CLASSES.slice(1).map(c => c.label), ADDITIONAL_CLASSES.map(defectLabel));
    }};
  }

  function trackRate(ms) {
    roundTrips.push(ms);
    if (roundTrips.length > 12) roundTrips.shift();
    const avg = roundTrips.reduce((a, b) => a + b, 0) / roundTrips.length;
    $("tally-fps").textContent = live ? (1000 / avg).toFixed(1) + " /s" : "—";
  }

  /* ── Live scanning ──────────────────────────────────────────── */

  async function tick() {
    if (!live || busy) return;
    busy = true;
    const started = performance.now();
    try {
      const alarmImage = stopOn.checked && keepFrame() ? held : undefined;
      const roll = rollFrame("Live");
      if (roll || !rollDetecting) {
        (roll ? detectors.draw(feed, roll.pending) : detectors.watch()).catch(error => console.warn("[boxes]", error));
      }
      greige.watch(started);
      const out = await scan({ tta: optTta.checked, grid: optGrid.checked, image: roll?.image || alarmImage });
      if (!out) { resetWatch(); return schedule(200); }
      if (!live) return; // stopped meanwhile: this result is out of date
      smoothed = smoothed
        ? smoothed.map((p, i) => p * (1 - SMOOTHING) + out.probs[i] * SMOOTHING)
        : out.probs.slice();
      render(smoothed);
      // Match the printed score to the recorded pixels, not earlier frames.
      roll?.finish(out.probs);
      paintTiles(out.tiles);
      $("spec-latency").textContent = out.ms.toFixed(0) + " ms";
      trackRate(performance.now() - started);
      watchScore(smoothed, started, mainAlarmClasses, mainWatch);
    } catch (err) {
      stopLive();
      showNote("Inference failed: " + err.message, true);
    } finally {
      busy = false;
      schedule(MIN_GAP_MS);
    }
  }

  function schedule(delay) {
    clearTimeout(timer);
    if (live) timer = setTimeout(tick, delay);
  }

  function startLive() {
    if (imageUrl || !cameraLive() || !session || showingHeld()) return;
    if (alarm) clearAlarm(); // a test mustn't hide a real alarm
    siren.unlock(); // browsers only allow sound after a click or key press
    live = true;
    fabricRoll.setLive(true);
    smoothed = null;
    roundTrips = [];
    resetWatch();
    btnLive.setAttribute("aria-pressed", "true");
    btnLiveText.textContent = "Hold";
    aperture.dataset.state = "live";
    freeze.hidden = true;
    showStop();
    schedule(0);
  }

  function stopLive() {
    live = false;
    fabricRoll.setLive(false);
    clearTimeout(timer);
    btnLive.setAttribute("aria-pressed", "false");
    btnLiveText.textContent = "Scan live";
    if (aperture.dataset.state === "live") aperture.dataset.state = "idle";
    $("tally-fps").textContent = "—";
    detectors.clear();
    resetWatch();
    showStop();
  }

  /* ── Auto-stop and alarm ────────────────────────────────────── */

  // Like a loom's stop motion. When the live defect score (100% minus Clean)
  // stays above the limit for the chosen time, scanning stops on that frame and
  // the alarm runs until someone clears it. It's separate from the "How
  // sure the AI must be" setting, which only decides the verdict.

  // A looping sound needs no timers, which browsers slow down in hidden tabs.
  const siren = (() => {
    const LOOP_S = 1.6;
    let ctx = null;
    let volume = null;
    let source = null;
    let voiceTimer = null;
    let unduck = null;

    function unlock() {
      try {
        if (!ctx) {
          const Audio = window.AudioContext || window.webkitAudioContext;
          ctx = new Audio();
          ctx.onstatechange = () => { if (alarm) showSound(); };
          volume = ctx.createGain();
          volume.connect(ctx.destination);
        }
        if (ctx.state !== "running") ctx.resume().catch(() => {});
      } catch (err) {
        console.warn("[alarm] Sound isn't available:", err);
      }
    }

    // High-low, twice, then a short rest. Odd harmonics cut through loom noise.
    function pattern() {
      const rate = ctx.sampleRate;
      const buffer = ctx.createBuffer(1, Math.round(rate * LOOP_S), rate);
      const data = buffer.getChannelData(0);
      [[0, 988], [0.3, 740], [0.6, 988], [0.9, 740]].forEach(([at, hz]) => {
        const length = Math.round(rate * 0.26);
        const first = Math.round(rate * at);
        for (let i = 0; i < length; i++) {
          const w = (2 * Math.PI * hz * i) / rate;
          const edge = Math.min(1, i / (rate * 0.01), (length - i) / (rate * 0.01)); // no clicks
          data[first + i] = edge * 0.6 * (Math.sin(w) + Math.sin(3 * w) / 3 + Math.sin(5 * w) / 5);
        }
      });
      return buffer;
    }

    function duck(on) {
      clearTimeout(unduck);
      if (volume) volume.gain.value = on ? 0.2 : 1;
      if (on) unduck = setTimeout(() => duck(false), 6000); // in case "end" never fires
    }

    // Installed voices only: online ones send the text to another company.
    function speak(message) {
      if (!window.speechSynthesis) return;
      const voice = speechSynthesis.getVoices().find((v) => v.localService && /^en/i.test(v.lang));
      if (!voice) return; // the siren carries on alone
      const line = new SpeechSynthesisUtterance(message);
      line.voice = voice;
      line.lang = voice.lang;
      line.onstart = () => { if (source) duck(true); };
      line.onend = line.onerror = () => duck(false);
      speechSynthesis.cancel();
      speechSynthesis.speak(line);
    }

    function stop() {
      clearInterval(voiceTimer);
      if (window.speechSynthesis) speechSynthesis.cancel();
      if (source) { source.stop(); source.disconnect(); source = null; }
      duck(false);
    }

    function start(message) {
      stop();
      unlock();
      if (ctx) {
        source = ctx.createBufferSource();
        source.buffer = pattern();
        source.loop = true;
        source.connect(volume);
        source.start();
      }
      speak(message);
      voiceTimer = setInterval(() => speak(message), 7000);
    }

    if (window.speechSynthesis) speechSynthesis.getVoices(); // starts loading the list
    return { unlock, start, stop, audible: () => !!ctx && ctx.state === "running" };
  })();

  function keepFrame(canvas = held, context = heldCtx) {
    if (!feed.videoWidth) return;
    if (canvas.width !== feed.videoWidth || canvas.height !== feed.videoHeight) {
      canvas.width = feed.videoWidth;
      canvas.height = feed.videoHeight;
    }
    context.drawImage(feed, 0, 0);
    return true;
  }

  function resetWatch(watch) {
    if (watch) {
      watch.since = null;
      watch.count = 0;
      watch.score = undefined;
    } else {
      alarmWatchVersion++;
      resetWatch(mainWatch);
      resetWatch(extraWatch);
    }
  }

  // The limit is compared with this same whole number, so the alarm can't say
  // "stopped at 50%" when the limit is 50%.
  const wholePercent = (score) => Math.round(score * 100);

  function watchScore(probs, at, classes, watch, frame) {
    const worst = worstDefect(probs);
    const score = classes.reduce((sum, name, index) =>
      alarmClassNames.has(name) ? sum + probs[index] : sum, 0);
    const name = classes[worst];
    if (!stopOn.checked || !alarmClassNames.has(name) || wholePercent(score) <= Number(stopLimit.value)) {
      resetWatch(watch);
    } else {
      if (watch.since === null) watch.since = at;
      watch.count += 1;
      if (watch.count >= STOP_MIN_READINGS && at - watch.since >= Number(stopHold.value)) {
        if (frame) {
          held.width = frame.width;
          held.height = frame.height;
          heldCtx.drawImage(frame, 0, 0);
        }
        const label = CLASSES.find(c => c.name === name)?.label ?? defectLabel(name);
        stopLive();
        raiseAlarm(label, score);
        return;
      }
    }
    watch.score = score;
    showStop();
  }

  function showStop() {
    const watching = [mainWatch, extraWatch];
    const above = watching.filter(watch => watch.since !== null);
    const scores = (above.length ? above : watching).map(watch => watch.score).filter(score => score !== undefined);
    const score = scores.length ? Math.max(...scores) : undefined;
    const limit = stopLimit.value + "%";
    const pct = score === undefined ? null : wholePercent(score) + "%";
    $("stop-value").textContent = limit;
    const hold = stopHold.selectedOptions[0].textContent;
    if (holdField.textContent !== hold) holdField.textContent = hold;
    stopLimit.setAttribute("aria-valuetext", limit);
    $("stop-on-text").textContent = stopOn.checked ? "On" : "Off";
    btnStopTest.textContent = alarm ? "Clear alarm" : "Test alarm";
    // While scanning, a test would cover up a real alarm.
    btnStopTest.disabled = live && !alarm;

    if (showingHeld()) return; // the alarm's own reading stays up
    let state = "idle";
    let text = "Paused. Press Scan live to resume watching.";
    if (!stopOn.checked) {
      state = "off";
      text = "Off. Scanning won't stop by itself, and the alarm won't sound.";
    } else if (live && above.length) {
      state = "above";
      text = `Above ${limit}. Selected defect score is ${pct}.`;
    } else if (live) {
      state = "watching";
      text = pct ? `Watching. Selected defect score is ${pct}.` : "Watching.";
    }
    stopPanel.dataset.state = state;
    $("stop-status").textContent = text;
    $("stop-fill").style.width = pct || "0%";
  }

  function showSound() {
    const base = alarm.test ? "This is a test. It stops by itself."
      : `Defect score ${alarm.pct}. Check the cloth, then clear the alarm. ${alarm.photoStatus}`;
    $("signal-body").textContent = siren.audible() ? base
      : base + " The alarm sound is blocked: click anywhere on the page to turn it on.";
  }

  function raiseAlarm(label, score, test = false) {
    clearTimeout(alarmTimer);
    const pct = test ? null : wholePercent(score) + "%";
    alarm = { test, pct, photoStatus: "Saving photo…" };
    siren.start(test ? "Alarm test." : `Defect found. ${label}. Check the cloth.`);

    signal.hidden = false;
    document.body.dataset.alarm = test ? "test" : "defect";
    if (test) {
      $("signal-title").textContent = "Alarm test";
      alarmTimer = setTimeout(clearAlarm, TEST_ALARM_MS);
    } else {
      held.hidden = false;
      freeze.hidden = true;
      btnLive.disabled = true;
      aperture.dataset.state = "defect";
      placeAperture();
      $("signal-title").textContent = `Scanning stopped: ${label}`;
      stopPanel.dataset.state = "alarm";
      $("stop-status").textContent = `Stopped at ${pct}. Closest match: ${label}.`;
      $("stop-fill").style.width = pct;
      detectors.refresh();
      recordAlarmPhoto(label, wholePercent(score), alarm);
    }
    showStop();
    // Give the browser a moment to allow the sound before saying it's blocked.
    $("signal-body").textContent = "";
    setTimeout(() => { if (alarm) showSound(); }, 300);
  }

  function clearAlarm() {
    if (!alarm) return;
    const wasHeld = showingHeld();
    clearTimeout(alarmTimer);
    alarm = null;
    siren.stop();
    signal.hidden = true;
    delete document.body.dataset.alarm;
    if (wasHeld) {
      detectors.clear();
      held.hidden = true;
      smoothed = null;
      btnLive.disabled = !cameraLive();
      placeAperture();
      // Keep "Camera lost" up if the camera went away during the alarm.
      if (cameraLive()) resetReadout("Standing by");
    }
    showStop();
  }

  /* "For at least" list. Focus stays on the field throughout, so leaving the
     field in any way (Tab, or a click elsewhere) closes the list. */
  let holdActive = 0;

  function buildHoldList() {
    [...stopHold.options].forEach((option, i) => {
      const li = document.createElement("li");
      li.id = "stop-hold-" + i;
      li.setAttribute("role", "option");
      li.textContent = option.textContent;
      li.addEventListener("pointermove", () => setHoldActive(i));
      li.addEventListener("click", () => chooseHold(i));
      holdList.appendChild(li);
    });
  }

  function setHoldActive(i) {
    holdActive = Math.max(0, Math.min(holdList.children.length - 1, i));
    [...holdList.children].forEach((li, n) => li.toggleAttribute("data-active", n === holdActive));
    holdField.setAttribute("aria-activedescendant", "stop-hold-" + holdActive);
  }

  // Scrolls only the list, never the page.
  function showHoldActive() {
    const li = holdList.children[holdActive];
    const top = li.offsetTop;
    const bottom = top + li.offsetHeight;
    if (top < holdList.scrollTop) holdList.scrollTop = top;
    else if (bottom > holdList.scrollTop + holdList.clientHeight) holdList.scrollTop = bottom - holdList.clientHeight;
  }

  function openHold() {
    holdList.hidden = false;
    holdField.setAttribute("aria-expanded", "true");
    [...holdList.children].forEach((li, n) =>
      li.setAttribute("aria-selected", String(n === stopHold.selectedIndex)));
    setHoldActive(stopHold.selectedIndex);
    // If there's no room below, scroll the page rather than open upwards.
    holdList.scrollIntoView({ block: "nearest" });
    showHoldActive();
  }

  function closeHold() {
    holdList.hidden = true;
    holdField.setAttribute("aria-expanded", "false");
    holdField.removeAttribute("aria-activedescendant");
  }

  function chooseHold(i) {
    closeHold();
    if (i === stopHold.selectedIndex) return; // don't restart the count for nothing
    stopHold.selectedIndex = i;
    stopHold.dispatchEvent(new Event("change"));
  }

  function holdKey(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "Escape") {
      const wasOpen = !holdList.hidden;
      closeHold();
      // Esc must always reach the alarm too.
      if (wasOpen && !alarm) { e.preventDefault(); e.stopPropagation(); }
      return;
    }
    const last = holdList.children.length - 1;
    const moves = { ArrowDown: holdActive + 1, ArrowUp: holdActive - 1, Home: 0, End: last };
    const isSelect = e.key === "Enter" || e.key === " ";
    if (!isSelect && !(e.key in moves)) return;
    // Otherwise Space would also take a capture.
    e.preventDefault();
    e.stopPropagation();
    if (holdList.hidden) {
      if (!e.repeat) openHold();
    } else if (isSelect) {
      if (!e.repeat) chooseHold(holdActive);
    } else {
      setHoldActive(moves[e.key]);
      showHoldActive();
    }
  }

  function updateAlarmClasses() {
    alarmClassNames.clear();
    alarmClassInputs.filter(input => input.checked).forEach(input => alarmClassNames.add(input.value));
    alarmClassInputs.forEach(input => {
      input.disabled = input.checked && alarmClassNames.size === 1;
    });
    btnStopSelectAll.disabled = alarmClassNames.size === alarmClassInputs.length;
    greige.showAlarmStatus();
  }

  function loadStopSettings() {
    try {
      const saved = JSON.parse(localStorage.getItem("fabric.autoStop")) || {};
      stopOn.checked = saved.on !== false;
      if (Number.isInteger(saved.limit) && saved.limit >= 1 && saved.limit <= 99) stopLimit.value = saved.limit;
      if ([...stopHold.options].some((o) => o.value === saved.hold)) stopHold.value = saved.hold;
      const classes = Array.isArray(saved.classes) ? saved.classes : [];
      const legacyAll = saved.classSelectionVersion !== 2 && mainAlarmClasses
        .filter(Boolean).every(name => classes.includes(name));
      if (!legacyAll && alarmClassInputs.some(input => classes.includes(input.value))) {
        alarmClassInputs.forEach(input => { input.checked = classes.includes(input.value); });
      }
    } catch {
      stopOn.checked = true; // storage blocked or damaged: use the defaults
    }
    updateAlarmClasses();
  }

  function changeStopSettings() {
    // The scale runs 0-100, but 0 would always stop and 100 never would.
    stopLimit.value = Math.max(1, Math.min(99, Number(stopLimit.value)));
    resetWatch(); // time above the old limit doesn't count towards the new one
    showStop();
    try {
      localStorage.setItem("fabric.autoStop", JSON.stringify({
        on: stopOn.checked, limit: Number(stopLimit.value), hold: stopHold.value,
        classes: alarmClassInputs.filter(input => input.checked).map(input => input.value),
        classSelectionVersion: 2,
      }));
    } catch {
      /* storage blocked: settings last until the page is reloaded */
    }
  }

  /* ── Cloud log (Supabase) ───────────────────────────────────── */

  // Optional. Each capture is also inserted into Supabase when
  // supabase-config.js is present. The camera, inference and local log never
  // wait on the network. log() resolves to null when all is well (or cloud
  // saving isn't set up), otherwise to a short description of what's missing.
  const INSERT_TIMEOUT_MS = 8000;
  const UPLOAD_TIMEOUT_MS = 15000;
  const NOT_SAVED = "not saved online";

  // Rejects if `work` takes too long, so a stalled request can't hide a failure.
  function withTimeout(work, ms) {
    let timeout;
    return Promise.race([
      work,
      new Promise((_, reject) => { timeout = setTimeout(() => reject(new Error("timed out")), ms); }),
    ]).finally(() => clearTimeout(timeout));
  }

  const newId = () =>
    self.crypto && crypto.randomUUID
      ? crypto.randomUUID()
      : "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) =>
          (c ^ (Math.random() * 16) >> (c / 4)).toString(16));

  // Same browser = same device across reloads. Storage can be blocked
  // (private mode, cleared site data), so fall back to one per page load.
  function deviceId() {
    try {
      let id = localStorage.getItem("fabric.deviceId");
      if (!id) { id = newId(); localStorage.setItem("fabric.deviceId", id); }
      return id;
    } catch {
      return newId();
    }
  }

  const cloud = (() => {
    const cfg = window.FABRIC_SUPABASE || {};
    if (!cfg.url || !cfg.anonKey) {
      console.info("[cloud] No supabase-config.js - captures stay local only.");
      return { enabled: false, async log() { return null; }, newSession() {} };
    }
    // Set up but unusable: every capture must say it wasn't saved.
    const broken = { enabled: true, async log() { return NOT_SAVED; }, newSession() {} };
    if (!window.supabase || !window.supabase.createClient) {
      console.warn("[cloud] Supabase client did not load (offline or CDN blocked) - captures stay local only.");
      return broken;
    }

    let client;
    try {
      client = window.supabase.createClient(cfg.url, cfg.anonKey, {
        auth: { persistSession: false, autoRefreshToken: false },
      });
    } catch (err) {
      console.warn("[cloud] Bad Supabase config - captures stay local only.", err);
      return broken;
    }

    const table = cfg.table || "captures";
    const bucket = cfg.bucket || "fabric-captures";
    const device = deviceId();
    let sessionId = newId();

    async function uploadImage(blob, fileName) {
      if (!blob || !client.storage) return null;
      try {
        let query = client.storage.from(bucket).upload(fileName, blob, {
          contentType: "image/jpeg",
          upsert: false,
        });
        const { error } = await withTimeout(query, UPLOAD_TIMEOUT_MS);
        if (error) {
          console.warn("[cloud] Image upload rejected:", error.message || error);
          return null;
        }
        return fileName;
      } catch (err) {
        console.warn("[cloud] Image upload failed:", err.message || err);
        return null;
      }
    }

    async function insert(row, blob) {
      const send = () => withTimeout(client.from(table).insert(row), INSERT_TIMEOUT_MS);
      const missing = [];
      try {
        if (blob) {
          const fileName = `${device}/${sessionId}_${Date.now()}_${row.class_name}.jpg`;
          const imagePath = await uploadImage(blob, fileName);
          if (imagePath) row.image_path = imagePath;
        }
        if (!row.image_path) missing.push("image");
        // No .select() afterwards: the anon role may insert but not read back.
        let { error } = await send();
        if (error && row.true_class && /true_class/.test(error.message || "")) {
          // Table predates the column: keep the capture, drop the label.
          console.warn("[cloud] Run supabase/captures.sql again to store operator labels.");
          delete row.true_class;
          missing.push("label");
          ({ error } = await send());
        }
        if (error && row.verdict === "uncertain" && /verdict_check/.test(error.message || "")) {
          // Table only allows defect/pass. Saving this as either would be wrong.
          console.warn("[cloud] Run supabase/captures.sql again to store \"Not sure\" captures.");
        }
        if (error) {
          console.warn("[cloud] Insert rejected:", error.message || error, row);
          return NOT_SAVED;
        }
        return missing.length ? `${missing.join(" and ")} ${NOT_SAVED}` : null;
      } catch (err) {
        console.warn("[cloud] Insert failed (offline?):", err.message || err, row);
        return NOT_SAVED;
      }
    }

    return {
      enabled: true,
      log(shot, blob) {
        const probabilities = {};
        CLASSES.forEach((c, i) => { probabilities[c.name] = Number(shot.probs[i].toFixed(6)); });
        const row = {
          captured_at: shot.at,
          session_id: sessionId,
          device_id: device,
          verdict: shot.verdict,
          class_name: shot.name,
          confidence: Number(shot.conf.toFixed(6)),
          probabilities,
          threshold: shot.threshold,
          model: MODEL_NAME,
        };
        // class_name is only the model's guess. The operator's label is what
        // retraining learns from. It's left off when unset, so tables that
        // predate the true_class column still accept unlabelled rows.
        if (shot.truth) row.true_class = shot.truth;
        // The capture path never awaits this; addShot only uses it to flag problems.
        return insert(row, blob);
      },
      // Clearing the log starts a new scan session, so rows from separate
      // rolls of cloth don't share an id.
      newSession() { sessionId = newId(); },
    };
  })();

  /* ── Capture ────────────────────────────────────────────────── */

  const alarmHistory = $("alarm-history");
  const alarmHistoryStatus = $("alarm-history-status");
  const alarmHistoryMore = $("alarm-history-more");
  const alarmPhotoIds = new Set();
  let nextAlarmPage = null;

  function alarmPhotoCard(photo, first = false) {
    const card = document.createElement("li");
    card.className = "shot shot--alarm";
    card.dataset.verdict = "defect";
    const link = document.createElement("a");
    link.target = "_blank";
    link.rel = "noopener";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = `View alarm photo: ${photo.defect}`;
    link.append(img);
    const meta = document.createElement("div");
    meta.className = "shot__meta";
    const name = document.createElement("div");
    name.className = "shot__class";
    name.textContent = photo.defect;
    const time = document.createElement("time");
    time.className = "shot__sub";
    time.dateTime = photo.captured_at;
    time.textContent = new Date(photo.captured_at).toLocaleString([], {
      dateStyle: "medium", timeStyle: "short",
    });
    meta.append(name, time);
    card.append(link, meta);
    alarmPhotoIds.add(photo.id);
    if (first) alarmHistory.prepend(card);
    else alarmHistory.append(card);
    return { img, link, meta };
  }

  const alarmPhotoUrl = id => `/api/alarm-captures/${id}`;

  async function loadAlarmHistory() {
    if (hosted) {
      alarmHistoryStatus.textContent = "Alarm photos stay in this tab until you reload or close it.";
      return;
    }
    alarmHistoryMore.disabled = true;
    try {
      const suffix = nextAlarmPage === null ? "" : `?before=${nextAlarmPage}`;
      const response = await fetch("/api/alarm-captures" + suffix, { cache: "no-store" });
      if (!response.ok) throw Error(`Alarm history: ${response.status}`);
      const { photos, next } = await response.json();
      for (const photo of photos) {
        if (alarmPhotoIds.has(photo.id)) continue;
        const { img, link } = alarmPhotoCard(photo);
        img.src = link.href = alarmPhotoUrl(photo.id);
      }
      nextAlarmPage = next;
      alarmHistoryStatus.textContent = alarmPhotoIds.size ? "" : "Alarm photos will appear here.";
      alarmHistoryMore.hidden = next === null;
      alarmHistoryMore.textContent = "Load older photos";
    } catch (error) {
      console.warn("[alarm photos]", error);
      alarmHistoryStatus.textContent = "Could not load alarm photos from the inspection station.";
      alarmHistoryMore.hidden = false;
      alarmHistoryMore.textContent = "Retry loading photos";
    } finally {
      alarmHistoryMore.disabled = false;
    }
  }

  async function recordAlarmPhoto(defect, score, currentAlarm) {
    const setStatus = text => {
      currentAlarm.photoStatus = text;
      if (alarm === currentAlarm) showSound();
    };
    const captured_at = new Date().toISOString();
    try {
      const blob = await new Promise(resolve => held.toBlob(resolve, "image/jpeg", 0.9));
      if (!blob) throw Error("Could not encode the alarm frame.");

      const id = crypto.randomUUID();
      const { img, link, meta } = alarmPhotoCard({ id, captured_at, defect }, true);
      const preview = URL.createObjectURL(blob);
      img.src = link.href = preview;
      if (hosted) {
        setStatus("Alarm photo available in this tab.");
        return;
      }
      const status = document.createElement("span");
      status.className = "shot__sub";
      status.setAttribute("role", "status");
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "btn btn--quiet shot__retry";
      retry.textContent = "Retry save";
      meta.append(status, retry);

      const upload = async () => {
        status.textContent = "Saving…";
        retry.hidden = true;
        const query = new URLSearchParams({ at: captured_at, defect, score });
        const url = alarmPhotoUrl(id);
        try {
          const response = await fetch(`${url}?${query}`, {
            method: "PUT", headers: { "Content-Type": "image/jpeg" }, body: blob,
          });
          if (!response.ok) throw Error(`Alarm photo save: ${response.status}`);
          img.src = link.href = url;
          URL.revokeObjectURL(preview);
          status.remove();
          retry.remove();
          alarmHistoryStatus.textContent = "";
          setStatus("Photo saved in Captures.");
        } catch (error) {
          console.warn("[alarm photos]", error);
          status.textContent = "Photo not saved";
          retry.hidden = false;
          setStatus("Photo not saved. Open Captures to retry.");
        }
      };
      retry.addEventListener("click", upload);
      await upload();
    } catch (error) {
      console.warn("[alarm photos]", error);
      alarmHistoryStatus.textContent = "Could not take the latest alarm photo.";
      setStatus("Could not take the alarm photo.");
    }
  }

  alarmHistoryMore.addEventListener("click", loadAlarmHistory);

  function describeBoxes(found) {
    const counts = new Map();
    for (const { name } of found) counts.set(name, (counts.get(name) || 0) + 1);
    return [...counts].map(([name, count]) =>
      name === "hole" ? count + (count === 1 ? " hole" : " holes") : defectLabel(name) + " × " + count
    ).join(" · ");
  }

  async function capture() {
    // The button is off while a capture runs. Space has to respect that too.
    if (btnCapture.disabled || !sourceReady() || !session) return;
    const { src } = geometry();
    if (!src) return;
    const truth = optTruth.value || null; // the label for this frame

    const roll = rollFrame("Capture");
    const image = roll?.image || picture();
    thumbCtx.drawImage(image, src.sx, src.sy, src.sw, src.sh, 0, 0, 256, 256);
    const thumb = thumbCanvas.toDataURL("image/jpeg", 0.72);
    const blobPromise = new Promise((resolve) => thumbCanvas.toBlob(resolve, "image/jpeg", 0.85));
    greige.watch();
    const boxPromise = roll?.pending || detectors.detect(image, src);
    freeze.src = thumb;
    freeze.hidden = false;
    setTimeout(() => { if (live) freeze.hidden = true; }, 260);

    btnCapture.disabled = true;
    try {
      // Captures always flip-average, whatever the live setting says.
      const out = await scan({ tta: true, grid: optGrid.checked, image });
      if (out) {
        roll?.finish(out.probs);
        smoothed = out.probs.slice();
        render(out.probs);
        paintTiles(out.tiles);
        $("spec-latency").textContent = out.ms.toFixed(0) + " ms";
        addShot(thumb, out.probs, blobPromise, truth, boxPromise);
      }
    } catch (err) {
      showNote("Capture failed: " + err.message, true);
    } finally {
      btnCapture.disabled = !sourceReady();
      if (!live) setTimeout(() => { freeze.hidden = true; }, 600);
    }
  }

  function addShot(thumb, probs, blobPromise, truth, boxPromise) {
    const t = threshold();
    const result = judge(probs, t);
    // As on screen: anything short of a pass names its closest defect.
    const shown = result === "pass" ? CLASSES[CLEAN] : CLASSES[worstDefect(probs)];
    const conf = result === "pass" ? probs[CLEAN] : 1 - probs[CLEAN];
    const label = result === "uncertain" ? "Not sure" : shown.label;
    const at = new Date();

    // Each label is for one capture. A leftover one would mislabel the next
    // cloth. Keep it if the operator has already picked a new one.
    if (truth && optTruth.value === truth) optTruth.value = "";

    const shot = { at: at.toISOString(), label, name: shown.name, conf, probs, verdict: result, threshold: t, truth };
    shots.unshift(shot);

    const li = document.createElement("li");
    li.className = "shot";
    li.dataset.verdict = result;
    li.innerHTML =
      `<img alt="Capture at ${at.toLocaleTimeString()}">` +
      `<div class="shot__meta"><div class="shot__class"></div><span class="shot__sub"></span><span class="shot__cloud" hidden></span></div>`;
    li.querySelector("img").src = thumb;
    shot.boxesReady = boxPromise.then(({primary, extra}) => {
      if (!primary && !extra) return;
      shot.boxes = [];
      shot.holeCount = primary?.filter(b => b.cls === 0).length;
      function annotate(detector, detections, names) {
        if (!detections?.length) return;
        const layer = document.createElement("div");
        layer.className = "shot__boxes";
        li.appendChild(layer);
        detector.paint(layer, detections, false);
        for (const { cls, conf, box, pinhole } of detections) {
          shot.boxes.push({ name: names[cls], confidence: conf, box, pinhole });
        }
      }
      annotate(boxes, primary, mainAlarmClasses.slice(1));
      annotate(extraBoxes, extra, ADDITIONAL_CLASSES);
      if (shot.boxes.length) {
        const summary = document.createElement("span");
        summary.className = "shot__sub shot__counts";
        summary.textContent = describeBoxes(shot.boxes);
        li.querySelector(".shot__meta").appendChild(summary);
      }
    });
    li.querySelector(".shot__class").textContent = label;
    const marked = truth && (result === "uncertain" || truth !== shown.name)
      ? ` · marked ${CLASSES.find((c) => c.name === truth).label}` : "";
    li.querySelector(".shot__sub").textContent =
      `${(conf * 100).toFixed(0)}% · ${at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}${marked}`;
    li.title = CLASSES.map((c, i) => `${c.label}: ${(probs[i] * 100).toFixed(1)}%`).join("\n");

    logEmpty.hidden = true;
    logStrip.insertBefore(li, logStrip.firstChild);
    btnExport.disabled = false;
    btnClear.disabled = false;
    updateTally();

    blobPromise.then((b) => cloud.log(shot, b)).then((problem) => {
      if (!problem) return;
      const tag = li.querySelector(".shot__cloud");
      tag.textContent = problem;
      tag.hidden = false;
      unsaved += 1; // counts even if the log has been cleared since
      showUnsaved();
    });
  }

  function showUnsaved() {
    cloudWarn.hidden = unsaved === 0;
    // Set only when needed, so screen readers announce each new problem once.
    cloudWarn.textContent = unsaved === 0 ? ""
      : `${unsaved} ${unsaved === 1 ? "capture wasn't" : "captures weren't"} fully saved online. ` +
        "Check the internet connection, and that the Supabase project isn't paused. " +
        "Export the CSV before clearing the log or closing this page. The CSV doesn't include images.";
  }

  function updateTally() {
    const total = shots.length;
    const defects = shots.filter((s) => s.verdict === "defect").length;
    const unsure = shots.filter((s) => s.verdict === "uncertain").length;
    const decided = total - unsure; // "Not sure" is neither a defect nor a pass
    $("tally-total").textContent = String(total);
    $("tally-defects").textContent = String(defects);
    $("tally-unsure").textContent = String(unsure);
    $("tally-rate").textContent = decided ? ((defects / decided) * 100).toFixed(0) + "%" : "—";
  }

  async function exportCsv() {
    const captures = shots.slice().reverse();
    await Promise.all(captures.map(s => s.boxesReady));
    const head = ["captured_at", "verdict", "class", "confidence", "true_class",
      ...CLASSES.map(c => "p_" + c.name), "hole_count", "detections"];
    const rows = captures.map(s => {
      const count = s.holeCount;
      const detections = s.boxes ? '"' + JSON.stringify(s.boxes).replaceAll('"', '""') + '"' : "";
      return [s.at, s.verdict, s.name, s.conf.toFixed(4), s.truth || "",
        ...s.probs.map(p => p.toFixed(4)), count, detections].join(",");
    });
    const blob = new Blob([[head.join(","), ...rows].join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `fabric-inspection-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "")}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function clearLog() {
    shots.length = 0;
    logStrip.querySelectorAll(".shot").forEach((n) => n.remove());
    logEmpty.hidden = false;
    btnExport.disabled = true;
    btnClear.disabled = true;
    optTruth.value = "";
    unsaved = 0;
    showUnsaved();
    updateTally();
    cloud.newSession();
  }

  /* ── Camera ─────────────────────────────────────────────────── */

  function showNote(text, isError) {
    clearTimeout(noteTimer); // or an older hint's timer would hide this one
    note.textContent = text;
    note.hidden = false;
    note.classList.toggle("viewport__note--error", !!isError);
  }
  function hideNote() { note.hidden = true; }

  async function listCameras() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    // Replacing the options changes the select's value, which some browsers
    // report as a change event. Ignore our own rebuild or we restart the
    // camera - and kill the live loop - every time the list refreshes.
    rebuilding = true;
    cameraSelect.innerHTML = "";
    // With nothing selected, picking any camera counts as a change - even if
    // there's only one left.
    if (lostDeviceId !== null) cameraSelect.add(new Option("Disconnected", ""));
    cams.forEach((cam, i) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${i + 1}`;
      if (cam.deviceId === currentDeviceId) opt.selected = true;
      cameraSelect.appendChild(opt);
    });
    cameraSelect.disabled = cams.length < (lostDeviceId !== null ? 1 : 2);
    rebuilding = false;
  }

  const idleHint = vHint.innerHTML; // our own markup from index.html

  // Clear the readout. The last verdict is about cloth that's no longer in view.
  function resetReadout(eyebrow) {
    $("lighting-note").hidden = true;
    $("lighting-note").textContent = "";
    detectors.clear();
    greige.reset();
    verdict.dataset.state = "idle";
    aperture.dataset.state = "idle";
    vEyebrow.textContent = eyebrow;
    vLabel.textContent = "—";
    vHint.innerHTML = idleHint;
    vFill.style.width = "0%";
    vConf.textContent = "--.-%";
    vRaw.textContent = "—";
    paintBars(CLASSES.map(() => 0), -1);
    [...tileGrid.children].forEach((c) => {
      c.style.backgroundColor = "transparent";
      c.dataset.hit = "0";
      c.firstChild.textContent = "";
    });
  }

  function cameraLost(source) {
    if (stream !== source) return; // an old stream, already replaced
    stopLive();
    stream = null;
    lostDeviceId = currentDeviceId || "";
    currentDeviceId = null;
    smoothed = null;
    feed.srcObject = null; // don't leave the last frame up looking live
    showPreview(false);
    freeze.hidden = true;
    btnLive.disabled = true;
    btnCapture.disabled = true;

    resetReadout("Camera lost");
    vHint.textContent = "Nothing is being inspected.";
    showNote("Camera disconnected. Inspection has stopped. Reconnect it, or choose another camera above.", true);
    listCameras().catch(() => {});
  }

  // Reconnect only to the camera that was lost. Taking whichever is available
  // could silently switch to one that isn't pointing at the cloth.
  async function onDeviceChange() {
    if (cameraStarting) { recheckCameras = true; return; }
    if (lostDeviceId === null) return;
    await listCameras();
    if (cameraStarting) { recheckCameras = true; return; }
    if (lostDeviceId === null) return;
    if (lostDeviceId && [...cameraSelect.options].some((o) => o.value === lostDeviceId)) {
      await startCamera(lostDeviceId);
    }
  }

  async function startCamera(deviceId) {
    if (cameraStarting) return;
    cameraStarting = true;
    $("start-preview").disabled = true;
    try {
      await openCamera(deviceId);
    } finally {
      cameraStarting = false;
      $("start-preview").disabled = false;
    }
    // One recheck per missed change, so a camera that won't open can't loop.
    if (recheckCameras) {
      recheckCameras = false;
      await onDeviceChange();
    }
  }

  async function inspectOpenImage() {
    if (!imageUrl || openedImage.src !== imageUrl || showingHeld()) return;
    const revision = ++imageScan;
    const current = () => revision === imageScan && imageUrl === openedImage.src;
    btnCapture.disabled = true;
    smoothed = null;
    resetReadout("Image opened");
    placeAperture();
    try {
      greige.watch();
      detectors.refresh();
      const roll = rollFrame("Image");
      const out = await scan({ tta: true, grid: optGrid.checked });
      if (!out || !current()) return;
      roll?.finish(out.probs);
      smoothed = out.probs.slice();
      render(out.probs);
      paintTiles(out.tiles);
      $("spec-latency").textContent = out.ms.toFixed(0) + " ms";
    } catch (err) {
      if (current()) showNote("Image inspection failed: " + err.message, true);
    } finally {
      if (current()) btnCapture.disabled = !session;
    }
  }

  async function openImage(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showNote("Choose an image file.", true);
      return;
    }
    const generation = ++imageGeneration;
    const nextUrl = URL.createObjectURL(file);
    try {
      const check = new Image();
      check.src = nextUrl;
      await check.decode();
      if (generation !== imageGeneration) return;
      stopLive();
      const oldUrl = imageUrl;
      openedImage.src = nextUrl;
      await openedImage.decode();
      if (generation !== imageGeneration) return;
      imageUrl = nextUrl;
      $("preview-prompt").hidden = true;
      openedImage.hidden = false;
      btnUseCamera.hidden = false;
      btnLive.disabled = true;
      freeze.hidden = true;
      showNote(`${file.name} opened. The image is inspected locally in this browser.`);
      if (oldUrl) URL.revokeObjectURL(oldUrl);
      await inspectOpenImage();
    } catch (err) {
      showNote("Could not open image: " + err.message, true);
    } finally {
      if (imageUrl !== nextUrl) URL.revokeObjectURL(nextUrl);
    }
  }

  function useCamera() {
    ++imageGeneration;
    const oldUrl = imageUrl;
    imageUrl = null;
    openedImage.hidden = true;
    openedImage.removeAttribute("src");
    btnUseCamera.hidden = true;
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    resetReadout("Standing by");
    placeAperture();
    btnLive.disabled = !cameraLive();
    btnCapture.disabled = !cameraLive();
    if (cameraLive()) startLive();
    else startCamera(null);
  }

  function showPreview(active) {
    $("preview-prompt").hidden = active || !!imageUrl;
    $("preview-status").hidden = !active || scanReady;
    if (!active && !imageUrl) {
      viewport.style.removeProperty("aspect-ratio");
      cameraSelect.replaceChildren(new Option("Off", ""));
      cameraSelect.disabled = true;
    }
  }

  $("start-preview").addEventListener("click", () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      showNote("Camera access requires HTTPS or localhost in a supported browser.", true);
      return;
    }
    showNote("Allow camera access in your browser to see the preview.");
    startCamera(null);
  });
  $("stop-preview").addEventListener("click", () => {
    if (stream) stream.getTracks().forEach(track => track.stop());
    feed.srcObject = stream = null;
    currentDeviceId = lostDeviceId = null;
    showPreview(false);
    hideNote();
  });

  async function openCamera(deviceId) {
    const resumeScan = live || currentDeviceId === null;
    stopLive();
    detectors.refresh();
    greige.reset();
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    feed.srcObject = null;
    const video = deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } };
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (err) {
      stream = null;
      const msg =
        err.name === "NotAllowedError" ? "Camera blocked. Allow camera access for this site, then try again."
        : err.name === "NotFoundError" ? "No camera found. Connect one and try again."
        : err.name === "NotReadableError" ? "Camera is busy. Close other apps or tabs using it, then try again."
        : "Could not start the camera: " + err.message;
      showPreview(false);
      showNote(msg, true);
      currentDeviceId = null;
      btnLive.disabled = true;
      btnCapture.disabled = true;
      return;
    }
    const opened = stream;
    const track = opened.getVideoTracks()[0];
    const s = track.getSettings ? track.getSettings() : {};
    currentDeviceId = s.deviceId || deviceId || null;
    if (lostDeviceId !== null) resetReadout("Standing by");
    lostDeviceId = null;
    // Fires on unplug or revoked permission, but not on our own track.stop().
    track.addEventListener("ended", () => cameraLost(opened));
    feed.srcObject = opened;
    await feed.play().catch(() => {});
    if (stream !== opened) return; // lost while starting
    showPreview(true);
    if (imageUrl) { await listCameras(); return; }
    if (scanReady) beginInspection(resumeScan);
    else hideNote();
    await listCameras();
  }

  function beginInspection(resumeScan) {
    const s = stream.getVideoTracks()[0].getSettings?.() || {};
    btnLive.disabled = showingHeld(); // clear the alarm first
    btnCapture.disabled = false;

    const size = s.width && s.height ? `${s.width}×${s.height}. ` : "";
    showNote(`Point the aperture at the cloth. ${size}Scanning starts automatically; Space captures, L pauses.`);
    noteTimer = setTimeout(hideNote, 4200);
    placeAperture();
    detectors.refresh();
    if (resumeScan) startLive();
  }

  /* ── Wiring ─────────────────────────────────────────────────── */

  btnLive.addEventListener("click", () => (live ? stopLive() : startLive()));
  btnCapture.addEventListener("click", capture);
  btnOpenImage.addEventListener("click", () => imageFile.click());
  imageFile.addEventListener("change", () => {
    const file = imageFile.files?.[0];
    imageFile.value = "";
    openImage(file);
  });
  btnUseCamera.addEventListener("click", useCamera);
  btnExport.addEventListener("click", exportCsv);
  btnClear.addEventListener("click", clearLog);
  cameraSelect.addEventListener("change", () => {
    if (rebuilding || !cameraSelect.value || cameraSelect.value === currentDeviceId) return;
    startCamera(cameraSelect.value);
  });

  optGrid.addEventListener("change", () => {
    tileGrid.hidden = !optGrid.checked;
    if (imageUrl) inspectOpenImage();
    if (!optGrid.checked) {
      [...tileGrid.children].forEach((c) => {
        c.style.backgroundColor = "transparent";
        c.dataset.hit = "0";
      });
    }
  });
  optFull.addEventListener("change", () => {
    placeAperture();
    detectors.clear();
    smoothed = null;
    resetWatch();
    if (imageUrl) inspectOpenImage();
  });
  optBoxes.addEventListener("change", detectors.change);
  optPinhole.addEventListener("change", detectors.change);

  stopOn.addEventListener("change", changeStopSettings);
  stopLimit.addEventListener("input", changeStopSettings);
  stopHold.addEventListener("change", changeStopSettings);
  function changeAlarmClasses() {
    updateAlarmClasses();
    changeStopSettings();
  }
  stopClassOptions.addEventListener("change", changeAlarmClasses);
  btnStopSelectAll.addEventListener("click", () => {
    alarmClassInputs.forEach(input => { input.checked = true; });
    changeAlarmClasses();
  });
  buildHoldList();
  holdField.addEventListener("click", () => (holdList.hidden ? openHold() : closeHold()));
  holdField.addEventListener("keydown", holdKey);
  holdField.addEventListener("blur", closeHold);
  holdList.addEventListener("mousedown", (e) => e.preventDefault()); // keep focus on the field
  btnStopTest.addEventListener("click", () => (alarm ? clearAlarm() : raiseAlarm(null, null, true)));
  $("btn-signal-clear").addEventListener("click", clearAlarm);
  // If the browser blocked the sound, the next click or key press allows it.
  ["pointerdown", "keydown"].forEach((type) =>
    document.addEventListener(type, () => { if (alarm) siren.unlock(); }, true));
  optThreshold.addEventListener("input", () => {
    thresholdOut.textContent = optThreshold.value + "%";
    if (smoothed) render(smoothed);
  });

  window.addEventListener("resize", () => {
    placeAperture();
    if (live) detectors.clear();
  });
  feed.addEventListener("loadedmetadata", placeAperture);
  feed.addEventListener("resize", placeAperture);
  new ResizeObserver(placeAperture).observe(viewport);

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && alarm) { e.preventDefault(); clearAlarm(); return; }
    if (!session || e.target.matches("input,select,textarea") || e.target.closest(".roll")) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return; // browser shortcuts, e.g. Ctrl+L
    if (e.code === "Space") { e.preventDefault(); if (!e.repeat) capture(); }
    else if (e.repeat) return; // a held key counts once
    else if (e.key === "l" || e.key === "L") { live ? stopLive() : startLive(); }
    else if (e.key === "g" || e.key === "G") { optGrid.checked = !optGrid.checked; optGrid.dispatchEvent(new Event("change")); }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && live) stopLive();
  });

  /* ── Is this model actually trained? ────────────────────────── */

  // A net saved before training returns the same logits for every image, so the
  // app would show confident labels that mean nothing. Push very different
  // plates through and measure how far the logits travel. Mirrors app.py.
  async function probeModel() {
    const plates = [[0, 0, 0], [255, 255, 255], [128, 128, 128]];
    const buffer = new Float32Array(5 * 3 * PIXELS);
    plates.forEach((rgb, i) => {
      workCtx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      workCtx.fillRect(0, 0, SIDE, SIDE);
      readInto(buffer, i * 3 * PIXELS);
    });
    [["v", 3], ["h", 4]].forEach(([axis, slot]) => {
      workCtx.fillStyle = "#000";
      workCtx.fillRect(0, 0, SIDE, SIDE);
      workCtx.fillStyle = "#fff";
      for (let k = 0; k < SIDE; k += 16) {
        if (axis === "v") workCtx.fillRect(k, 0, 1, SIDE);
        else workCtx.fillRect(0, k, SIDE, 1);
      }
      readInto(buffer, slot * 3 * PIXELS);
    });

    const logits = await runBatch(buffer, 5);
    const n = CLASSES.length;
    let spread = 0;
    for (let c = 0; c < n; c++) {
      let mean = 0;
      for (let i = 0; i < 5; i++) mean += logits[i * n + c];
      mean /= 5;
      let variance = 0;
      for (let i = 0; i < 5; i++) variance += (logits[i * n + c] - mean) ** 2;
      spread += Math.sqrt(variance / 5);
    }
    spread /= n;
    return { spread, trained: spread > 0.15 };
  }

  /* ── Boot ───────────────────────────────────────────────────── */

  (async function boot() {
    buildTiles();
    buildBars();
    paintBars(CLASSES.map(() => 0), -1);
    thresholdOut.textContent = optThreshold.value + "%";
    $("cloud-note").hidden = !cloud.enabled;
    loadStopSettings();
    showStop();
    loadAlarmHistory();

    btnLive.disabled = btnCapture.disabled = cameraSelect.disabled = true;
    optBoxes.disabled = optPinhole.disabled = $("greige-model").disabled = true;
    if (privateModels) {
      showPreview(false);
      hideNote();
    }
    let health;
    while (!health) {
      if (privateModels) {
        await inspectionModels.select();
      }
      showNote("Loading inspection models...");
      try {
        const loaded = await loadModel();
        session = loaded.session;
        health = await probeModel();
        $("spec-backend").textContent = loaded.backend;
      } catch (err) {
        if (!privateModels) {
          showNote("Could not load fabric_model.onnx: " + err.message, true);
          return;
        }
        if (session) await session.release().catch(() => {});
        session = null;
        inspectionModels.clear();
        hideNote();
        $("model-error").textContent = "Could not open fabric_model.onnx. Check the model files and try again.";
        $("model-error").hidden = false;
        console.warn("[models]", err);
      }
    }
    scanReady = true;
    document.documentElement.dataset.ready = "";
    $("preview-status").hidden = $("preview-prompt").hidden = true;
    btnOpenImage.disabled = false;
    optBoxes.disabled = optPinhole.disabled = $("greige-model").disabled = false;
    if (!health.trained) {
      $("alert-body").textContent =
        "Weights match an untrained initialisation - every frame returns the same prediction " +
        "regardless of what the camera sees. Retrain the model and replace fabric_model.pt to " +
        `get real results. Logit spread across black, white, grey and striped test plates is ` +
        `${health.spread.toFixed(4)} — a trained network moves by whole units. Everything ` +
        "below still works; the numbers just do not mean anything yet.";
      $("alert").hidden = false;
    }

    detectors.boot();
    greige.start();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showNote("Camera unavailable here. Open an image to inspect it.", true);
      return;
    }
    navigator.mediaDevices.addEventListener("devicechange", () => {
      onDeviceChange().catch((err) => console.warn("[camera] Reconnect failed:", err));
    });
    if (cameraLive() && feed.videoWidth) beginInspection(true);
    else if (!cameraStarting) await startCamera(null);
  })();
})();
