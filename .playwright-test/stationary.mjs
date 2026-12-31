import {chromium} from 'playwright';
import assert from 'node:assert/strict';
import path from 'node:path';
const browser=await chromium.launch({channel:'msedge',headless:true});
try {
const p=await browser.newPage({viewport:{width:390,height:844}});
const errors=[];
p.on('pageerror',e=>{errors.push(String(e)); console.log(e)});
await p.route('**/*',r=>{
 const url=new URL(r.request().url());
 if(url.host==='localhost:8118' && ['/','/styles.css','/model-source.js','/roll.js','/app.js'].includes(url.pathname)) return r.fulfill({path:path.resolve('static',url.pathname==='/'?'index.html':url.pathname.slice(1))});
 return r.abort();
});
await p.addInitScript(()=>{
 localStorage.setItem('fabric.autoStop',JSON.stringify({on:false}));
 navigator.mediaDevices.getUserMedia=async()=>{
   const c=document.createElement('canvas');c.width=640;c.height=360;
   const ctx=c.getContext('2d');ctx.fillStyle='#ddd';
   setInterval(()=>{ctx.fillRect(0,0,640,360);if(!window.moved){ctx.fillStyle='#222';ctx.fillRect(110,60,90,60);ctx.fillStyle='#ddd'}},60);
   return c.captureStream(15);
 };
 window.ort={env:{wasm:{}},Tensor:class{constructor(t,b,d){this.n=d[0]}},InferenceSession:{create:async()=>({run:async({input})=>({logits:{data:Float32Array.from({length:input.n*6},(_,i)=>i%6===(input.n===1?0:1)?9+i:0)}})})}};
 window.Worker=class{
   constructor(url){this.url=url}
   postMessage({id}){
     const hit=this.url.startsWith('yolo-worker') && (id===1 || window.forceHit);
     setTimeout(()=>this.onmessage?.({data:{id,boxes:hit?[{cls:0,box:[.1,.1,.4,.4],conf:.93}]:[]}}),id===1?2800:60);
   }
   terminate(){}
 };
});
await p.goto('http://localhost:8118/');
await p.waitForSelector('#box-layer .box',{timeout:9000});
await p.waitForFunction(()=>document.querySelector('#box-count').textContent.includes('Previous'),null,{timeout:4000});
await p.waitForTimeout(3000);
assert.equal(await p.locator('#box-layer .box').count(),1);
await p.evaluate(()=>window.moved=true);
await p.waitForSelector('#box-layer .box',{state:'detached',timeout:2000});
await p.click('#btn-live');
await p.evaluate(()=>{
 document.getElementById('opt-boxes').click();
 window.forceHit=true;
});
await p.click('.roll summary');
await p.click('#roll-record');
await p.click('#btn-capture');
await p.waitForSelector('#roll-print:enabled');
const [report]=await Promise.all([p.waitForEvent('popup'),p.click('#roll-print')]);
await report.waitForSelector('button:enabled');
assert.equal(await report.locator('figure b').innerText(),'1');
assert.match(await report.innerText('article'),/1\. Hole .*93%/);
assert.equal(await report.locator('figure i').evaluate(e=>e.style.left),'10%');
assert.deepEqual(errors,[]);
console.log('Passed slow detection, stationary misses, changed cloth and numbered report with screen boxes off');
}finally{await browser.close()}
