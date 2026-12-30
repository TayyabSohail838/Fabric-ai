// Production smoke test. Never select files, request a camera or send a capture.
import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import { chromium } from "playwright";

const browser = await chromium.launch({channel:"msedge",headless:true});
try {
  const page = await browser.newPage({permissions:[]});
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  const url = "https://fabric-ai-gamma.vercel.app/";
  const response = await page.goto(url);
  assert.equal(response.status(),200);
  await page.locator("#select-models").waitFor();
  assert.equal(await page.locator("#private-models a").getAttribute("href"), "http://localhost:8000/");
  assert.equal(await page.locator("#lighting-note").count(),1);
  const script = await page.locator('script[src^="app.js"]').getAttribute("src");
  const remote = await page.request.get(new URL(script,url).href);
  const normalize = text => text.replaceAll("\r\n","\n");
  assert.ok(normalize(await remote.text()) === normalize(await readFile("static/app.js","utf8")),
    "Production JavaScript differs from the local build");
  const models = (await readdir("static")).filter(name => name.endsWith(".onnx"));
  assert.ok(models.length);
  for (const name of models) {
    const result = await page.request.head(url+name);
    assert.equal(result.status(),404,name);
  }
  assert.deepEqual(errors,[]);
  console.log("Production ready", script, "private models returning 404", models.length);
} finally {
  await browser.close();
}
