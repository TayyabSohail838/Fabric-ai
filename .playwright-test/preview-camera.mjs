// Run against the local Vercel build or test only the preview on production.
import assert from "node:assert/strict";
import { mkdir, readdir } from "node:fs/promises";
import { resolve } from "node:path";
import { chromium } from "playwright";

const live = process.argv.includes("--live");
const url = live ? "https://fabric-ai-gamma.vercel.app/" : "http://localhost:8089/";
const browser = await chromium.launch({channel:"msedge",headless:true});
try {
  const page = await browser.newPage({permissions:[]});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  if (!live) await page.route(url+"**", route => {
    const path = new URL(route.request().url()).pathname.slice(1) || "index.html";
    if (path === "supabase-config.js") return route.fulfill({body:"",contentType:"text/javascript"});
    if (!/^[\w.-]+\.(html|js|css)$/.test(path)) return route.abort();
    return route.fulfill({path:resolve("dist",path)});
  });
  await page.addInitScript(() => {
    window.requests = 0;
    navigator.mediaDevices.enumerateDevices = async () => [
      {deviceId:"sample",kind:"videoinput",label:"Test camera"}
    ];
    navigator.mediaDevices.getUserMedia = async () => {
      if (++window.requests === 1) throw new DOMException("Blocked","NotAllowedError");
      const canvas = document.createElement("canvas");
      canvas.width=640;
      canvas.height=360;
      const ctx = canvas.getContext("2d");
      const stream = canvas.captureStream(8);
      const paint = () => {
        ctx.fillStyle="#ccc";
        ctx.fillRect(0,0,640,360);
        ctx.fillStyle="#233";
        ctx.fillRect(0,0,12,360);
        ctx.fillRect(628,0,12,360);
      };
      paint();
      const timer = setInterval(() => {
        if (stream.active) paint();
        else clearInterval(timer);
      },125);
      window.testStream=stream;
      return stream;
    };
  });
  await page.goto(url);
  await page.locator("#start-preview").waitFor();
  await page.evaluate(()=>document.fonts.ready);
  await mkdir(".playwright-mcp",{recursive:true});
  async function layouts(phase) {
    for (const width of [1280,820,375,320]) {
      await page.setViewportSize({width,height:800});
      await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
      const size = await page.evaluate(() => {
        const box = id => document.getElementById(id).getBoundingClientRect();
        const v = box("viewport"), a = box("aperture");
        return {width:document.documentElement.scrollWidth, height:v.height, ratio:a.width/a.height,
          inside:a.left>=v.left-1 && a.right<=v.right+1 && a.top>=v.top-1 && a.bottom<=v.bottom+1};
      });
      assert.equal(size.width,width,phase+" overflow at "+width);
      assert.ok(size.height>=(phase==="setup"?260:155));
      if (phase === "scan") assert.ok(size.inside && Math.abs(size.ratio-16/9)<.01,JSON.stringify(size));
      if ([1280,375].includes(width)) await page.screenshot({path:".playwright-mcp/"+phase+"-"+width+".png"});
    }
  }
  await layouts("setup");
  assert.equal(await page.evaluate(()=>window.requests),0);
  await page.locator("#start-preview").click();
  await page.getByText("Camera blocked.",{exact:false}).waitFor();
  const start = async () => {
    await page.locator("#start-preview").click();
    await page.locator("#preview-status").waitFor();
    await page.waitForFunction(()=>document.querySelector("#feed").videoWidth===640);
    assert.equal(await page.locator(".readout").isVisible(),false);
  };
  await start();
  await layouts("preview");
  await page.locator("#stop-preview").click();
  assert.equal(await page.evaluate(()=>window.testStream.active),false);
  await start();
  if (!live) {
    const models = (await readdir("static")).filter(f=>f.endsWith(".onnx")).map(f=>resolve("static",f));
    await page.locator("#model-files").setInputFiles(models);
    await page.locator('#btn-live[aria-pressed="true"]').waitFor();
    await page.locator("#box-layer[data-count]").waitFor({state:"attached"});
    assert.equal(await page.evaluate(()=>window.requests),3);
    await layouts("scan");
    assert.equal(await page.locator("#preview-status").isVisible(),false);
  }
  assert.deepEqual(errors,[]);
  console.log("Passed",live?"production preview":"local preview and scanning","at 1280, 820, 375 and 320 px");
} finally {
  await browser.close();
}
