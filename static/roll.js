// Opt-in, tab-local print spool. Keep compressed frames, not live video buffers.
const fabricRoll = (() => {
  const el = id => document.getElementById("roll-" + id);
  const record = el("record"), print = el("print"), clear = el("clear");
  let active = false, rows = [], generation = 0, pending = 0, bytes = 0, warning = "";
  const percent = n => Math.round(n * 100) + "%";
  const zones = [
    ["Top left corner", "Top center", "Top right corner"],
    ["Middle left", "Center", "Middle right"],
    ["Bottom left corner", "Bottom center", "Bottom right corner"]
  ];
  function locationOnPhoto(frame, [left, top, right, bottom]) {
    // Boxes are relative to the inspected crop. Captions refer to the full photo.
    const {sx, sy, sw, sh} = frame.src;
    const third = n => Math.max(0, Math.min(2, Math.floor(n * 3)));
    const col = third((sx + (left + right) * sw / 2) / frame.width);
    const row = third((sy + (top + bottom) * sh / 2) / frame.height);
    return zones[row][col];
  }
  const speed = el("speed"), start = el("start");
  const metres = n => n.toFixed(2) + " m";
  let live = false, travel = null, timer;
  // Anchor each uninterrupted interval to a monotonic clock. Frame rate and
  // inference delays must not change the recorded distance.
  function position(now = performance.now()) {
    if (!travel) return null;
    return travel.base + (travel.since === null ? 0 : (now - travel.since) * travel.speed / 60000);
  }
  function displayPosition() {
    el("position").textContent = travel
      ? "Est. " + metres(position()) + (travel.since === null ? " · Paused" : " · " + travel.speed + " m/min")
      : speed.value && !active ? "Ready to estimate" : "Metre tracking off";
  }
  function syncTravel() {
    clearInterval(timer);
    if (travel) {
      const now = performance.now();
      travel.base = position(now);
      travel.since = active && live ? now : null;
      if (travel.since !== null) timer = setInterval(displayPosition, 250);
    }
    displayPosition();
  }
  function showExample() {
    const rate = speed.valueAsNumber > 0 ? speed.valueAsNumber : 20;
    const offset = start.valueAsNumber > 0 ? start.valueAsNumber : 0;
    const format = n => Number(n.toFixed(2)) + " m";
    el("example").textContent = "Example at " + rate + " m/min from " + format(offset);
    const table = el("example").parentElement;
    [.5, 1, 2, 3, 5].forEach((minutes, i) => {
      table.tBodies[0].rows[i].cells[1].textContent = format(offset + minutes * rate);
    });
  }
  showExample();
  start.oninput = showExample;
  speed.oninput = () => { displayPosition(); showExample(); };
  const lengthHint = el("length").textContent;
  function resetLength() { el("length").textContent = lengthHint; }
  el("width").onchange = resetLength;
  function setLive(value) { live = value; syncTravel(); }
  function update() {
    start.disabled = active || !!travel || rows.length > 0;
    speed.disabled = active || (!travel && rows.length > 0);
    record.textContent = active ? "Pause roll" : rows.length ? "Resume roll" : "Start roll";
    record.setAttribute("aria-pressed", String(active));
    print.disabled = !rows.length || pending > 0;
    clear.disabled = !rows.length && !travel;
    el("status").textContent = (active ? "Recording" : "Stopped") + " · " + rows.length +
      (rows.length === 1 ? " frame" : " frames") + (pending ? " · " + pending + " processing" : "") +
      (active ? " · Pause before printing." : "") + " " + warning;
  }
  record.onclick = () => {
    if (!active) {
      if (!speed.reportValidity() || !start.reportValidity()) return;
      if (travel || speed.value !== "") {
        if (!(speed.valueAsNumber > 0)) {
          warning = "Enter a positive line speed to track metres.";
          update();
          speed.focus();
          return;
        }
        const initial = Number(start.value);
        travel ??= { initial, base: initial, since: null };
        travel.speed = speed.valueAsNumber;
      }
    }
    active = !active;
    warning = "";
    syncTravel();
    update();
  };
  clear.onclick = () => {
    if (!confirm("Discard this print roll? Captures and alarm history will stay intact.")) return;
    generation++;
    rows = [];
    active = false;
    travel = null;
    start.value = "0";
    showExample();
    resetLength();
    syncTravel();
    pending = bytes = 0;
    warning = "";
    update();
  };
  function stop(message) { active = false; warning = message; syncTravel(); update(); }
  function snapshot(image, src, source, camera = false) {
    if (bytes >= 192 * 1024 * 1024 || pending >= 16) {
      stop("Recording paused at the storage or processing limit. Print and clear before continuing.");
      return;
    }
    try {
      const at = new Date(), metre = camera ? position() : null;
      const canvas = document.createElement("canvas");
      canvas.width = image.videoWidth || image.naturalWidth || image.width;
      canvas.height = image.videoHeight || image.naturalHeight || image.height;
      canvas.getContext("2d").drawImage(image, 0, 0);
      return { canvas, src, source, at, generation, metre, speed: travel?.speed };
    } catch {
      stop("Could not copy this frame. Recording paused.");
    }
  }
  function add(frame, verdict, label, score, detection, checks, main, extra) {
    if (generation !== frame.generation) return;
    const { canvas, src, at, source } = frame;
    const { width, height } = canvas;
    const row = { verdict, label, score, source, at, marks: [], width, height, src,
      metre: frame.metre, speed: frame.speed };
    rows.push(row);
    resetLength();
    pending++;
    update();
    const jpeg = new Promise(resolve => {
      const scale = Math.min(1, 1200 / width, 2400 / height);
      const copy = document.createElement("canvas");
      copy.width = Math.max(1, Math.round(width * scale));
      copy.height = Math.max(1, Math.round(height * scale));
      copy.getContext("2d").drawImage(canvas, 0, 0, copy.width, copy.height);
      copy.toBlob(resolve, "image/jpeg", .91);
    });
    Promise.all([jpeg, detection]).then(([blob, result]) => {
      if (generation !== frame.generation) return;
      if (!blob) throw Error("Missing image");
      row.blob = blob;
      bytes += blob.size;
      for (const [items, names] of [[result.primary, main], [result.extra, extra]]) {
        for (const item of items || []) {
          row.marks.push({ label: item.pinhole ? "Pinhole" : names[item.cls], box: item.box, conf: item.conf });
        }
      }
      row.note = !checks.boxes ? "Defect boxes off" :
        !result.primary || !result.extra ? "Box review incomplete" : "";
      if (checks.pins && !result.pins) row.note += " Pinhole review unavailable";
      if (result.retained) row.note += " Previous detection on unchanged fabric.";
      if (verdict === "defect" && !row.marks.some(m => m.label === label)) {
        row.note += " " + label + " flagged by classifier. Exact location unconfirmed.";
      }
    }).catch(() => {
      if (generation === frame.generation) stop("A frame could not be saved. Recording paused.");
    }).finally(() => {
      if (generation === frame.generation) { pending--; update(); }
    });
  }

  print.onclick = () => {
    const preview = window.open("", "_blank");
    if (!preview) { warning = "Allow pop-ups to preview this roll."; update(); return; }
    const doc = preview.document, mm = Number(el("width").value);
    doc.title = "Fabric roll inspection";
    const make = (parent, tag, text = "") => {
      const node = doc.createElement(tag);
      node.textContent = text;
      parent.append(node);
      return node;
    };
    const css = make(doc.head, "style", `
      *{box-sizing:border-box}body{margin:0;background:#e4dfd3;color:#111;font:9pt/1.35 Arial,sans-serif}
      nav{padding:14px;text-align:center;background:white}button{padding:9px 18px;margin:5px}
      main{width:${mm}mm;padding:4mm;background:white;margin:12px auto}
      article,footer{padding:3mm 0;border-top:1px dashed;break-inside:avoid}
      h1,h2{font-size:13pt;margin:0 0 2mm}p{margin:1mm 0}
      figure{position:relative;margin:1.5mm 0}img{width:100%;display:block}
      i{position:absolute;border:2px solid #bf230d;outline:1px solid white;print-color-adjust:exact}
      figure b{position:absolute;border:1px solid #111;background:white;color:black;
        font:700 8pt/13px Arial;text-align:center;min-width:15px;print-color-adjust:exact}
      i.area{border:1px dashed black}strong{font-size:10pt}
      @media print{nav{display:none}body{background:white}main{margin:0}}
    `);
    const nav = make(doc.body, "nav");
    const button = make(nav, "button", "Preparing frames…");
    button.disabled = true;
    button.onclick = () => preview.print();
    const hint = make(nav, "div");
    const paper = make(doc.body, "main");
    const frames = rows.slice().sort((a,b) => a.at - b.at);
    const previewGeneration = generation;
    const end = position();
    make(paper, "h1", "Fabric inspection");
    make(paper, "p", frames[0].at.toLocaleString() + " – " + frames.at(-1).at.toLocaleString());
    const totals = new Map(), marks = new Map();
    const count = (map, key) => map.set(key, (map.get(key) || 0) + 1);
    const images = [];
    frames.forEach((r, index) => {
      const block = make(paper, "article");
      const locations = [...new Set(r.marks.map(m => m.label))];
      make(block, "strong", "#" + (index+1) + " · " +
        (locations.length ? "Marked: " + locations.join(", ") : r.label));
      if (travel) make(block, "div", r.metre === null ? "Position unavailable" :
        "Est. " + metres(r.metre) + " · " + r.speed + " m/min");
      make(block, "div", r.source + " · " + r.at.toLocaleTimeString());
      make(block, "div", "Frame classifier: " + r.label + " · Defect score " + percent(r.score));
      count(totals, r.label);
      const figure = make(block, "figure");
      if (!r.blob) { make(figure, "p", "Image unavailable"); return; }
      const img = make(figure, "img");
      img.src = preview.URL.createObjectURL(r.blob);
      images.push(img.decode());
      const { sx, sy, sw, sh } = r.src;
      function box([a,b,c,d], area = false) {
        const mark = make(figure, "i");
        mark.className = area ? "area" : "";
        Object.assign(mark.style, {
          left: (sx + a*sw)*100/r.width + "%", top: (sy + b*sh)*100/r.height + "%",
          width: (c-a)*sw*100/r.width + "%", height: (d-b)*sh*100/r.height + "%"
        });
      }
      if (sx || sy || sw !== r.width || sh !== r.height) {
        box([0,0,1,1], true);
        make(block, "div", "Dashed area inspected only");
      }
      r.marks.forEach((m, i) => {
        box(m.box);
        count(marks, m.label);
        const tag = make(figure, "b", String(i+1));
        const [x,y,,bottom] = m.box;
        tag.style.left = "min(" + (sx+x*sw)*100/r.width + "%, 100% - 21px)";
        tag.style.top = y < .12 ? "min(" + (sy+bottom*sh)*100/r.height + "%, 100% - 15px)" :
          "max(0px, " + (sy+y*sh)*100/r.height + "% - 15px)";
        const caption = make(block, "div", (i+1) + ". " + m.label + " · " + percent(m.conf) + " · ");
        make(caption, "b", locationOnPhoto(r, m.box));
      });
      if (!r.marks.length && r.verdict !== "defect") {
        make(block, "div", "No defect location marked.");
      }
      if (r.note) make(block, "div", r.note);
    });
    if (travel) {
      let entries = 0;
      frames.forEach((r, i) => {
        if (r.verdict !== "defect" && !r.marks.length) return;
        const entry = make(paper, "article");
        if (entries++ === 0) make(entry, "h2", "Defect positions");
        const labels = new Set(r.marks.map(m => m.label));
        if (r.verdict === "defect" && !labels.has(r.label)) labels.add(r.label + " (unlocated)");
        make(entry, "strong", "#" + (i+1) + " · " + (r.metre === null ? "Position unavailable" : "Est. " + metres(r.metre)));
        make(entry, "div", [...labels].join(" · "));
      });
    }
    const report = make(paper, "footer");
    make(report, "h2", "End of roll report");
    if (travel) {
      make(report, "strong", "Estimated travel · " + metres(end - travel.initial));
      make(report, "div", "Start " + metres(travel.initial) + " · End " + metres(end));
      make(report, "p", "Frame positions use entered line speed and live recording time. All marks in a frame share its position. Pauses exclude travel.");
    }
    const defects = frames.filter(r => r.verdict === "defect").length;
    const decided = frames.filter(r => r.verdict !== "uncertain").length;
    make(report, "strong", frames.length + (frames.length === 1 ? " frame" : " frames") + " · " + defects + " flagged by classifier");
    make(report, "p", "Frames with location marks · " + frames.filter(r => r.marks.length).length);
    make(report, "p", "Defect rate excluding unsure frames: " + (decided ? percent(defects/decided) : "N/A"));
    for (const [label,n] of totals) make(report, "div", label + " · " + n);
    make(report, "p", "Location marks · " + frames.reduce((sum,r) => sum+r.marks.length,0));
    for (const [label,n] of marks) make(report, "div", label + " · " + n);
    make(report, "p", "Marks are estimates. Repeated views can show the same defect.");
    Promise.all(images).then(() => {
      // Keep each page within common PDF page limits. Let the print engine
      // break between frames when the spool spans several metres.
      const mmPerPixel = 25.4 / 96;
      const length = Math.ceil(paper.getBoundingClientRect().height * mmPerPixel) + 2;
      // Balance equal-size pages around whole frames, including the final report.
      const blocks = [...paper.querySelectorAll("article,footer")];
      const sizes = blocks.map(node => node.getBoundingClientRect().height * mmPerPixel);
      const header = (blocks[0].getBoundingClientRect().top - paper.getBoundingClientRect().top) * mmPerPixel;
      function pagesNeeded(limit) {
        let used = header, pages = 1;
        for (const size of sizes) {
          if (used + size > limit - 6) { pages++; used = 0; }
          used += size;
        }
        return pages;
      }
      const pages = length <= 2500 ? 1 : pagesNeeded(2500);
      let page = Math.min(length, 2500);
      if (pages > 1) {
        let low = Math.ceil(length / pages);
        while (low < page) {
          const mid = Math.floor((low + page) / 2);
          if (pagesNeeded(mid) <= pages) page = mid;
          else low = mid + 1;
        }
      }
      css.textContent += `@page{size:${mm}mm ${page}mm;margin:0}`;
      if (generation === previewGeneration && frames.length === rows.length && Number(el("width").value) === mm) {
        el("length").textContent = "Estimated paper length · " + (page * pages / 1000).toFixed(2) +
          " m (" + page * pages + " mm) at " + mm + " mm wide, printed at 100% scale.";
      }
      hint.textContent = mm + " mm wide · Approx. " + (page*pages/1000).toFixed(2) +
        " m of paper. Use matching roll stock, 100% scale and no headers or footers." +
        (pages > 1 ? " Page length " + page + " mm. Disable cutting between pages." : "");
      button.textContent = "Print / Save PDF";
      button.disabled = false;
    }).catch(() => { hint.textContent = "A frame failed to load. Close this preview and retry."; });
  };
  return { get active() { return active; }, setLive, snapshot, add };
})();
