// Test the public inspector with real inference and synthetic video only.
import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import { chromium } from "playwright";

const browser = await chromium.launch({channel:"msedge",headless:true});
try {
  const context = await browser.newContext({permissions:[]});
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("requestfailed", r => console.warn(r.url(),r.failure()));
  await page.route("**/*",r => r.request().method() === "GET" ? r.continue() : r.abort());
  await page.addInitScript(() => {
    localStorage.setItem("fabric.autoStop",JSON.stringify({on:false}));
    navigator.mediaDevices.enumerateDevices = async () => [{deviceId:"test",kind:"videoinput",label:"Test"}];
    navigator.mediaDevices.getUserMedia = async () => {
      const c=document.createElement("canvas");
      c.width=640;
      c.height=360;
      const ctx=c.getContext("2d");
      ctx.fillStyle="#ccc";
      setInterval(()=>ctx.fillRect(0,0,640,360),100);
      return c.captureStream(10);
    };
  });
  const url = process.argv[2] || "https://fabric-ai-gamma.vercel.app/";
  const response = await page.goto(url);
  assert.equal(response.status(),200);
  assert.equal(await page.locator("#private-models").isVisible(),false);
  for (const selector of [".controls",".readout","#greige-model",".roll"]) {
    assert.ok(await page.locator(selector).first().isVisible(),selector);
  }
  await page.waitForFunction(()=>document.querySelector("#spec-latency").textContent.includes("ms"),null,{timeout:90000});
  console.log("Inference",await page.locator("#spec-latency").textContent(),await page.locator("#verdict-label").textContent());
  await page.close();
  const files=(await readdir("dist")).filter(n=>n!=="supabase-config.js");
  assert.equal(files.filter(n=>n.endsWith(".onnx")).length,11);
  for (const name of files) {
    const result=await page.context().request.get(url+(name==="index.html"?"":name));
    assert.equal(result.status(),200,name);
    const data=await result.body(), local=await readFile("dist/"+name);
    assert.ok(name.endsWith(".onnx") ? data.equals(local) :
      data.toString().replaceAll("\r\n","\n")===local.toString().replaceAll("\r\n","\n"),name);
    await result.dispose();
  }
  assert.deepEqual(errors,[]);
  console.log("Verified",files.length,"files including all 11 models");
} finally {
  await browser.close();
}
