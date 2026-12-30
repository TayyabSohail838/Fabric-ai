// Exercise real workers and capture/export with an isolated, cloud-free local origin.
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile, readdir, writeFile } from "node:fs/promises";
import { basename, extname, resolve, sep } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

const hosted = process.argv.includes("--private");
const root = resolve(hosted ? "dist" : "static");
const quick = process.argv.includes("--quick");
const unexpected = [];
const run = resolve("experiments/multi_holes");
const real = resolve("experiments/yolo_hole_localization/dataset");
const manifest = async path => JSON.parse(await readFile(resolve(path, "manifest.json"), "utf8"));
const files = [];
for (const row of await manifest(run)) {
  if (row.split === "test" && basename(row.image).startsWith("multi_")) {
    files.push({ path: resolve(run, row.image), type: row.boxes.length ? "three" : "neps", truth: row.boxes });
  }
}
for (const row of await manifest(real)) {
  if (row.split === "test" && ["full","clean","wide","detail"].includes(row.view)) {
    files.push({ path: resolve(real, row.image), type: row.view, truth: row.boxes.map(([,box]) => box) });
  }
}
files.push({path: resolve("data/greige_real_extra/test/neps/aitex_00001.jpg"), type:"real_nep", truth:[]});
const server = createServer(async (req, res) => {
  const route = new URL(req.url, "http://localhost").pathname;
  if (hosted && (route.endsWith(".onnx") || req.method !== "GET")) unexpected.push(route);
  if (route === "/supabase-config.js") return res.writeHead(200, {"Content-Type":"text/javascript"}).end("");
  const fixture = /^\/fixture\/(\d+)$/.exec(route);
  const path = fixture ? files[Number(fixture[1])]?.path : resolve(root, "." + (route === "/" ? "/index.html" : route));
  if (!path || (!fixture && !path.startsWith(root + sep))) return res.writeHead(404).end();
  try {
    const body = await readFile(path);
    const types = {".js":"text/javascript", ".html":"text/html", ".css":"text/css", ".jpg":"image/jpeg"};
    res.writeHead(200, {"Content-Type": types[extname(path)] || "application/octet-stream"}).end(body);
  } catch { res.writeHead(404).end(); }
});
await new Promise(done => server.listen(0, "127.0.0.1", done));
const client = new Client({ name: "fabric-multi-hole-sqa", version: "1" });
async function call(name, args) {
  const result = await client.callTool({name, arguments:args}, undefined, {timeout:120000});
  const value = result.content.map(item => item.text || "").join("\n");
  if (result.isError || value.includes("### Error")) throw Error(value.slice(0,1200));
  return value;
}
const init = resolve(run, "fixture-camera-off.js");
await writeFile(init, `navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("Off","NotFoundError") };
const create = URL.createObjectURL.bind(URL);
URL.createObjectURL = blob => {
  if (blob.type.startsWith("text/csv")) blob.text().then(text => window.exported = text);
  return create(blob);
};`);
try {
  await client.connect(new StdioClientTransport({command:process.execPath, cwd:process.cwd(),
    args:[".playwright-test/node_modules/@playwright/mcp/cli.js","--isolated","--browser","msedge",
      "--headless","--ignore-roots","--init-script",init,"--snapshot-mode","none"]}));
  await call("browser_navigate", {url:"http://127.0.0.1:"+server.address().port+"/"});
  if (hosted) {
    const paths = (await readdir("static")).filter(name => name.endsWith(".onnx")).map(name => resolve("static", name));
    const setup = await call("browser_evaluate", {function:`() =>
      !document.querySelector("dialog[open]") && !document.getElementById("viewport").hidden &&
      !document.getElementById("preview-prompt").hidden &&
      document.querySelector("#private-models a").href === "http://localhost:8000/"`});
    assert.match(setup, /Result\s+true/);
    for (const selection of [paths.slice(0,1), paths.slice(1)]) {
      await call("browser_click", {target:"#select-models",element:"Choose model files"});
      await call("browser_file_upload", {paths:selection});
      if (selection.length === 1) await call("browser_wait_for", {text:"Missing or empty files",time:5});
    }
  }
  await call("browser_wait_for", {text:"Experimental model ready",time:40});
  const pins = process.argv.includes("--pins");
  if (pins) await call("browser_click", {target:"label:has(#opt-pinhole)",element:"Pinhole review"});
  const report = [];
  const cases = quick ? [0,1,2,4,7,10,60,65,77,83,100,files.length-1] : files.map((_,i) => i);
  for (let start = 0; start < cases.length; start += 8) {
    const selected = cases.slice(start,start+8);
    const out = resolve(run,"mcp-batch.json");
    await call("browser_evaluate", {filename:out,format:"json",function:`async () => {
      const get = id => document.getElementById(id);
      const wait = async check => {
        const deadline = Date.now()+20000;
        while (!check()) {
          if (Date.now()>deadline) throw Error("Timeout: "+get("viewport-note").textContent);
          await new Promise(done=>setTimeout(done,15));
        }
      };
      if (!get("cloud-note").hidden || !get("opt-full").checked) throw Error("Expected full-frame local test");
      const rows = [];
      for (const index of ${JSON.stringify(selected)}) {
        const file = await (await fetch("/fixture/"+index)).blob();
        const transfer = new DataTransfer();
        const name = "fabric-"+index+".jpg";
        transfer.items.add(new File([file],name,{type:"image/jpeg"}));
        get("image-file").files = transfer.files;
        const start = performance.now();
        get("image-file").dispatchEvent(new Event("change",{bubbles:true}));
        await wait(()=>get("viewport-note").textContent.includes(name) && !get("btn-capture").disabled &&
          get("box-layer").hasAttribute("data-count") && get("greige-box-layer").hasAttribute("data-count"));
        const ms = Math.round(performance.now()-start);
        const markers = [...get("box-layer").children].filter(b=>b.textContent.startsWith("Hole"));
        markers.push(...get("pinhole-layer").children);
        const boxes = markers.map(b=>{
          const [x,y,w,h] = ["left","top","width","height"].map(k=>parseFloat(b.style[k])/100);
          return [x,y,x+w,y+h];
        });
        const entry = {index,ms,boxes,pins:get("pinhole-layer").children.length};
        if (boxes.length && !get("box-count").textContent.startsWith(String(boxes.length)+" ")) throw Error("Count mismatch");
        if (index===1) {
          get("btn-capture").click();
          await wait(()=>get("log-strip").querySelector(".shot__counts"));
          entry.counts = get("log-strip").querySelector(".shot__counts").textContent;
          get("btn-export").click();
          await wait(()=>window.exported);
          entry.csv = window.exported;
          if (get("log-strip").querySelectorAll(".shot__boxes .box").length !== boxes.length)
            throw Error("The capture and displayed hole count disagree for the three-hole fixture");
          get("opt-boxes").click();
          if (get("box-layer").children.length) throw Error("Old boxes survived the switch");
          get("opt-boxes").click();
          await wait(()=>get("box-layer").dataset.count==="3");
        }
        rows.push(entry);
      }
      return rows;
    }`});
    const rows = JSON.parse(await readFile(out,"utf8"));
    for (const row of rows) {
      const {path,type,truth} = files[row.index];
      const pending = truth.slice();
      for (const [x0,y0,x1,y1] of row.boxes) {
        const i = pending.findIndex(([a,b,c,d]) => {
          const area = Math.max(0,Math.min(c,x1)-Math.max(a,x0))*Math.max(0,Math.min(d,y1)-Math.max(b,y0));
          return area/((x1-x0)*(y1-y0)+(c-a)*(d-b)-area) >= .25;
        });
        if (i>=0) pending.splice(i,1);
      }
      report.push({...row,file:basename(path),type,targets:truth.length,found:truth.length-pending.length});
    }
    if (!quick && !hosted) await writeFile(resolve(run,pins ? "browser-pins.json" : "browser.json"),JSON.stringify(report,null,2));
    console.log("Checked",report.length);
  }
  const capture = report.find(r=>r.csv);
  assert.deepEqual(unexpected, []);
  assert.equal(capture.found,3);
  assert.equal(capture.boxes.length,3);
  assert.doesNotMatch(capture.counts,/neps/i);
  assert.match(capture?.counts || "",/3 holes/);
  assert.match(capture.csv,/,3,"\[/);
  const times = report.slice(1).map(r=>r.ms).sort((a,b)=>a-b);
  console.log("Median ms",times[Math.floor(times.length/2)],"captured",capture.counts);
  for (const type of new Set(report.map(r=>r.type))) {
    const group = report.filter(r=>r.type===type);
    const matches = group.reduce((n,r)=>n+r.found,0);
    console.log(type,group.length,"frames",matches,"of",group.reduce((n,r)=>n+r.targets,0),
      "extra",group.reduce((n,r)=>n+r.boxes.length-r.found,0),
      "exact",group.filter(r=>r.boxes.length===r.targets&&r.targets===r.found).length);
  }
} finally {
  await client.close();
  server.close();
}
