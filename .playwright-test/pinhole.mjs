import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { basename, extname, resolve, sep } from "node:path";
import { chromium } from "playwright";

const root = resolve("static");
const dim = process.argv.includes("--dim");
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".jpg": "image/jpeg" };
const audit = "experiments/holes_2026-12-29_sqa/frames";
const files = (await readFile("real_greige_samples/holes_2026-12-29/sqa_frames.csv", "utf8"))
  .trim().split(/\r?\n/).slice(1).map(line => line.split(","));
const server = createServer(async (req, res) => {
  const route = new URL(req.url, "http://localhost").pathname;
  if (route === "/supabase-config.js") return res.writeHead(200, { "Content-Type": types[".js"] }).end("");
  if (route === "/test-camera.jpg") {
    return res.writeHead(200, { "Content-Type": types[".jpg"] }).end(await readFile("tmp/holes_drive/IMG_7791_12.jpg"));
  }
  const file = resolve(root, "." + (route === "/" ? "/index.html" : route));
  if (!file.startsWith(root + sep)) return res.writeHead(403).end();
  try {
    const bytes = await readFile(file);
    res.writeHead(200, { "Content-Type": types[extname(file)] || "application/octet-stream" }).end(bytes);
  } catch { res.writeHead(404).end(); }
});
await new Promise(done => server.listen(0, "127.0.0.1", done));
let browser;
try {
  browser = await chromium.launch({ channel: "msedge", headless: true });
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  await page.addInitScript(lowLight => {
    if (!navigator.mediaDevices) return;
    window.pinholeFixtureEnabled = false;
    window.pinholeTrace = [];
    const BrowserWorker = window.Worker;
    window.Worker = class extends BrowserWorker {
      constructor(url) {
        super(url);
        if (url.startsWith("pinhole-worker")) {
          this.addEventListener("message", ({ data }) => window.pinholeTrace.push(["received", data]));
          const send = this.postMessage.bind(this);
          this.postMessage = (data, transfer) => {
            window.pinholeTrace.push(["sent", data.id, data.width, data.height]);
            return send(data, transfer);
          };
        }
      }
    };
    navigator.mediaDevices.enumerateDevices = async () =>
      [{ kind: "videoinput", deviceId: "fixture", label: "Fixture camera" }];
    navigator.mediaDevices.getUserMedia = async () => {
      if (!window.pinholeFixtureEnabled) throw new DOMException("Test camera is off", "NotFoundError");
      const canvas = document.createElement("canvas");
      const image = new Image();
      image.src = "/test-camera.jpg";
      await image.decode();
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      const context = canvas.getContext("2d");
      if (lowLight) context.filter = "brightness(28%)";
      context.drawImage(image, 0, 0);
      const stream = canvas.captureStream(4);
      const timer = setInterval(() => {
        if (stream.getVideoTracks()[0].readyState === "ended") clearInterval(timer);
        else context.drawImage(image, 0, 0);
      }, 250);
      return stream;
    };
  }, dim);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => {
    if (message.text().startsWith("[pinhole review]")) console.error(message.text());
  });
  await page.goto("http://127.0.0.1:" + server.address().port + "/");
  await page.locator("#btn-open-image:not([disabled])").waitFor({ timeout: 60000 });
  await page.getByText("No camera found.", { exact: false }).waitFor();
  if (await page.locator("#stop-on").isChecked()) await page.locator("label:has(#stop-on)").click();
  const boxes = page.locator("label:has(#opt-boxes)");
  if (await page.locator("#opt-boxes").isChecked()) await boxes.click();
  const toggle = page.locator("label:has(#opt-pinhole)");
  const status = page.locator("#pinhole-status");
  const report = [];
  for (const [source, x, y] of files) {
    for (const positive of [true, false]) {
      const path = resolve(positive ? `tmp/holes_drive/${source}.jpg` : `${audit}/${source}_new_clean.jpg`);
      await page.locator("#image-file").setInputFiles(path);
      if (!report.length) {
        await page.waitForFunction(filename => document.querySelector("#viewport-note").textContent.includes(filename),
                                   basename(path));
        await toggle.click();
      }
      await page.waitForFunction(filename => {
        const note = document.querySelector("#viewport-note").textContent;
        const status = document.querySelector("#pinhole-status").textContent;
        return note.includes(filename) && /^(Possible pinhole|No pinhole candidate|Pinhole review unavailable)/.test(status);
      }, basename(path), { timeout: 35000 }).catch(async error => {
        console.error(basename(path), await status.textContent(), await page.locator("#viewport-note").textContent(),
                      JSON.stringify(await page.evaluate(() => window.pinholeTrace.slice(-12))), errors);
        throw error;
      });
      assert.doesNotMatch(await status.textContent(), /unavailable/);
      await page.locator("#btn-capture:not([disabled])").waitFor();
      const result = await page.evaluate(() => {
        const marker = document.querySelector("#pinhole-layer .box");
        const image = document.querySelector("#opened-image");
        const scale = Math.min(1, 768 / Math.max(image.naturalWidth, image.naturalHeight));
        return {
          detected: !!marker,
          x: marker ? parseFloat(marker.style.left) / 100 : null,
          y: marker ? parseFloat(marker.style.top) / 100 : null,
          width: image.naturalWidth * scale, height: image.naturalHeight * scale,
          main: document.querySelector("#verdict-label").textContent,
        };
      });
      const localized = positive && result.detected &&
        Math.hypot((x - result.x) * result.width, (y - result.y) * result.height) <= 12;
      report.push({ source, positive, localized, ...result });
    }
  }
  assert(report.some(row => row.localized));
  assert(report.some(row => !row.positive && !row.detected));
  const reportPath = dim ? "data/fabric_check/camera.json" : "experiments/peak_filter/browser.json";
  await writeFile(reportPath, JSON.stringify({ report, liveFixture: false }, null, 2));
  await page.evaluate(() => { window.pinholeFixtureEnabled = true; });
  await page.locator("#btn-use-camera").click();
  await page.locator("#btn-live:not([disabled])").waitFor({ timeout: 60000 });
  await page.evaluate(() => {
    const feed = document.querySelector("#feed");
    const viewport = document.querySelector("#viewport");
    viewport.style.aspectRatio = feed.videoWidth + "/" + feed.videoHeight;
    window.dispatchEvent(new Event("resize"));
  });
  if (await page.locator("#btn-live").getAttribute("aria-pressed") !== "true") await page.locator("#btn-live").click();
  await page.waitForFunction(() =>
    /^(Possible pinhole|No pinhole candidate|Pinhole review unavailable)/.test(
      document.querySelector("#pinhole-status").textContent), null, { timeout: 30000 }).catch(async error => {
        console.error("Live camera", await page.locator("#btn-live").getAttribute("aria-pressed"),
                      await status.textContent(), await page.locator("#viewport-note").textContent(),
                      JSON.stringify(await page.evaluate(() => window.pinholeTrace.slice(-12))), errors);
        throw error;
      });
  assert.match(await status.textContent(), /^Possible pinhole/);
  if (dim) await page.locator("#lighting-note").waitFor({state:"visible"});
  assert.ok(await page.locator("#pinhole-layer .box").count() >= 1);
  await toggle.click();
  assert.equal(await page.locator("#pinhole-layer .box").count(), 0);
  assert.equal(await status.isHidden(), true);
  assert.equal(await page.locator("#tally-total").textContent(), "0");
  assert.deepEqual(errors, []);
  await writeFile(reportPath, JSON.stringify({ report, liveFixture: true }, null, 2));
  console.log(JSON.stringify({ localized: report.filter(row => row.localized).length,
    reviewFlags: report.filter(row => row.positive && row.detected).length,
    falseFlags: report.filter(row => !row.positive && row.detected).length, liveFixture: true }));
} finally {
  await browser?.close();
  server.close();
}
