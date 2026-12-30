import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { execFileSync } from "node:child_process";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";


const root = resolve("static");
const run = resolve("data/fabric_check");
const dim = process.argv.includes("--dim");
const baseline = process.argv.includes("--baseline");
const tag = (dim ? "dim" : "browser") + (baseline ? "-baseline" : "");
const app = baseline ? execFileSync("git",["show","c55874c:static/app.js"]) : null;
let casesToTest = JSON.parse(await readFile(resolve(run,"manifest.json"),"utf8"));
if (dim) {
  const mill = "experiments/yolo_hole_localization/dataset";
  const samples = JSON.parse(await readFile(resolve(mill,"manifest.json"),"utf8"));
  casesToTest = [
    ...samples.filter(r=>r.split==="test" && ["full","detail","clean"].includes(r.view))
      .map(r=>({image:mill+"/"+r.image.replaceAll("\\","/"),source:r.view,
        labels:[r.boxes.length?"hole":"defect_free"],holes:r.boxes.filter(([c])=>c===0).map(([,b])=>b)})),
    ...casesToTest.filter(r=>r.holes?.length),
    ...casesToTest.filter(r=>r.source==="archive" && r.labels[0]==="defect_free").slice(0,20),
  ];
}
const files = casesToTest.map(row => {
  const path = resolve(row.image);
  if (!(path.startsWith(resolve("data")+sep) || path.startsWith(resolve("experiments/yolo_hole_localization/dataset")+sep)) || extname(path)!==".jpg") throw Error("Invalid fixture");
  return {...row,path};
});
const server = createServer(async (req, res) => {
  const route = new URL(req.url, "http://localhost").pathname;
  if (route === "/api/alarm-captures") return res.writeHead(200, {"Content-Type":"application/json"}).end('{"photos":[],"next":null}');
  if (app && route === "/app.js") return res.writeHead(200, {"Content-Type":"text/javascript"}).end(app);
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
const client = new Client({ name: "fabric-other-cloth", version: "1" });
async function call(name, args) {
  const result = await client.callTool({name, arguments:args}, undefined, {timeout:120000});
  const value = result.content.map(item => item.text || "").join("\n");
  if (result.isError || value.includes("### Error")) throw Error(value.slice(0,1200));
  return value;
}
const init = resolve(run, tag+"-camera-off.js");
await writeFile(init, `if (navigator.mediaDevices) navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("Off","NotFoundError") };
`);
try {
  await client.connect(new StdioClientTransport({command:process.execPath, cwd:process.cwd(),
    args:[".playwright-test/node_modules/@playwright/mcp/cli.js","--isolated","--browser","msedge",
      "--headless","--ignore-roots","--init-script",init,"--snapshot-mode","none"]}));
  await call("browser_navigate", {url:"http://127.0.0.1:"+server.address().port+"/"});
  console.log("App loaded", tag);
  await call("browser_wait_for", {text:"Experimental model ready",time:40});
  console.log("Models ready");

  const report = [];
  const results = resolve(run, tag+".json");
  const cases = files.map((_,i) => i);
  await call("browser_click", {target:"label:has(#opt-pinhole)",element:"Pinhole review"});
  for (let start = 0; start < cases.length; start += 16) {
    const selected = cases.slice(start,start+16);
    const out = resolve(".playwright-mcp",tag+"-batch.json");
    await call("browser_evaluate", {filename:out,format:"json",function:`async () => {
      const get = id => document.getElementById(id);
      const wait = async check => {
        const deadline = Date.now()+20000;
        while (!check()) {
          if (Date.now()>deadline) throw Error("Timeout: "+get("viewport-note").textContent);
          await new Promise(done=>setTimeout(done,15));
        }
      };
      if (!get("cloud-note").hidden || !get("opt-full").checked || !get("opt-pinhole").checked || !get("opt-boxes").checked || get("opt-threshold").value !== "60") throw Error("Expected full-frame local test");
      const rows = [];
      for (const index of ${JSON.stringify(selected)}) {
        let file = await (await fetch("/fixture/"+index)).blob();
        if (${dim}) {
          // Simulate a dim sensor with uneven light. No changes to stored images.
          const bitmap = await createImageBitmap(file);
          const c = new OffscreenCanvas(bitmap.width,bitmap.height);
          const ctx = c.getContext("2d");
          ctx.drawImage(bitmap,0,0);
          bitmap.close();
          const pixels=ctx.getImageData(0,0,c.width,c.height);
          for(let p=0;p<pixels.data.length;p+=4) {
            const gain=.19+.17*((p/4)%c.width)/c.width;
            for(let k=0;k<3;k++) pixels.data[p+k]=pixels.data[p+k]*gain+2;
          }
          ctx.putImageData(pixels,0,0);
          file=await c.convertToBlob({type:"image/jpeg",quality:.92});
        }
        const transfer = new DataTransfer();
        const name = "fabric-"+index+".jpg";
        transfer.items.add(new File([file],name,{type:"image/jpeg"}));
        get("image-file").files = transfer.files;
        const start = performance.now();
        get("image-file").dispatchEvent(new Event("change",{bubbles:true}));
        await wait(()=>get("viewport-note").textContent.includes(name) && !get("btn-capture").disabled &&
          get("box-layer").hasAttribute("data-count") && get("greige-box-layer").hasAttribute("data-count"));
        const ms = Math.round(performance.now()-start);

        if (get("pinhole-status").textContent.includes("unavailable")) throw Error("No pinhole worker");
        const boxes = ["box-layer","greige-box-layer","pinhole-layer"].flatMap(layer =>
          [...get(layer).children].map(b => {
            const [x,y,w,h]=["left","top","width","height"].map(k=>parseFloat(b.style[k])/100);
            return {layer,label:b.textContent.split(" ").slice(0,-1).join(" "),box:[x,y,x+w,y+h]};
          }));
        rows.push({index,ms,boxes,corrected:get("lighting-note")?.hidden===false,
          state:get("verdict").dataset.state,verdict:get("verdict-raw").textContent,
          confidence:get("verdict-conf").textContent});
      }
      return rows;
    }`});
    for (const result of JSON.parse(await readFile(out, "utf8"))) {
      assert.equal(result.index,report.length);
      assert.ok(["clean","uncertain","defect"].includes(result.state));
      const {path,...fixture}=files[result.index];
      report.push({...fixture,...result});
    }
    await writeFile(results,JSON.stringify(report,null,2));
    console.log("Checked",report.length,"of",files.length);
  }
  assert.equal(report.length,files.length);
  const messages=await call("browser_console_messages",{level:"warning"});
  console.log(messages.slice(0,600));
} finally {
  await client.close();
  server.close();
}
