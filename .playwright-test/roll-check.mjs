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
   setInterval(()=>ctx.fillRect(0,0,640,360),60);
   return c.captureStream(15);
 };
 window.ort={env:{wasm:{}},Tensor:class{constructor(t,b,d){this.n=d[0]}},InferenceSession:{create:async()=>({run:async({input})=>({logits:{data:Float32Array.from({length:input.n*6},(_,i)=>i%6===(input.n===1?0:1)?9+i:0)}})})}};
 window.Worker=class{constructor(url){this.url=url}postMessage({id}){setTimeout(()=>this.onmessage?.({data:{id,boxes:this.url.includes('greige')?[]:[{cls:0,box:[.1,.1,.4,.4],conf:.93}]}}),10)}terminate(){}};
});
await p.goto('http://localhost:8118/');
await p.click('.roll summary');
assert(await p.isDisabled('#roll-print'));
await p.waitForSelector('#btn-live[aria-pressed=true]',{timeout:6000});
await p.fill('#roll-start','12.5');
await p.fill('#roll-speed','60');
await p.click('#roll-record');
await p.waitForFunction(()=>parseInt(document.querySelector('#roll-status').textContent.split('·')[1])>=3,null,{timeout:6000});
await p.click('#btn-live');
const stopped=await p.textContent('#roll-position');
assert.match(stopped,/Paused/);
await p.click('#btn-capture');
await p.waitForSelector('#roll-print:enabled');
const [livePreview]=await Promise.all([p.waitForEvent('popup'),p.click('#roll-print')]);
await livePreview.waitForSelector('button:enabled');
assert.match(await livePreview.textContent('main'),/Live/);
assert.match(await livePreview.textContent('main'),/Capture/);
assert.match(await livePreview.textContent('main'),/Defect positions/);
assert.match(await livePreview.textContent('footer'),/Start 12.50 m/);
assert.equal(await p.textContent('#roll-position'),stopped);
await livePreview.close();
p.once('dialog',d=>d.accept());await p.click('#roll-clear');
await p.evaluate(()=>{
 const record=document.querySelector('#roll-record');
 const speed=document.querySelector('#roll-speed');
 document.querySelector('#roll-start').value='5';
 let clock=1000;
 performance.now=()=>clock;
 record.click();
 fabricRoll.setLive(true);
 clock+=10000;
 record.click();
 clock+=60000;
 speed.value='30';
 record.click();
 clock+=4000;
 fabricRoll.setLive(false);
 delete performance.now;
});
assert.equal(await p.textContent('#roll-position'),'Est. 17.00 m · Paused');
p.once('dialog',d=>d.accept());await p.click('#roll-clear');
await p.fill('#roll-speed','');
await p.click('#roll-record');
await p.setInputFiles('#image-file','data/yolo/greige_13/ds/images/test/real_00001.jpg');
await p.waitForSelector('#roll-print:enabled',{timeout:8000});
await p.click('#roll-record');
console.log(await p.textContent('#roll-status'));
for(const width of ['101.6','76.2','80']){
 await p.selectOption('#roll-width',width);
 if(width==='80') await p.evaluate(async()=>{
 const canvas=document.createElement('canvas');canvas.width=640;canvas.height=480;
 for(let i=0;i<70;i++){
 const f=fabricRoll.snapshot(canvas,{sx:0,sy:0,sw:640,sh:480},'Live');
 fabricRoll.add(f,'pass','Clean',.04,Promise.resolve({primary:[],extra:[]}),{boxes:true},[],[]);
 if(i%8===7)await new Promise(done=>setTimeout(done,90));
 }
 });
 await p.waitForSelector('#roll-print:enabled');
 const [q]=await Promise.all([p.waitForEvent('popup'),p.click('#roll-print')]);
 await q.waitForSelector('button:enabled',{timeout:5000});
 const summary=await q.textContent('footer');
 console.log(width,summary,await q.textContent('nav'));
 assert(summary.includes('Hole'));assert(await q.locator('figure i').count()>0);
 assert.equal(await q.locator('article').count(),width==='80'?71:1);
 const pdf=await q.pdf({preferCSSPageSize:true,path:'tmp/roll-'+width+'.pdf'});
 const s=pdf.toString('latin1');
 const pages=s.match(/\/MediaBox[^\]]+\]/g);
 console.log(pages);assert(width==='80'?pages.length>=2:pages.length===1);
 assert(Math.abs(Number(pages[0].split(' ')[3])-Number(width)*72/25.4)<2);
 await q.close();
}
p.on('dialog',d=>d.accept());await p.click('#roll-clear');assert(await p.isDisabled('#roll-print'));
await p.evaluate(()=>{
 const canvas=document.createElement('canvas');
 canvas.width=900;canvas.height=600;
 const full={sx:0,sy:0,sw:900,sh:600};
 const add=(src,primary,verdict='defect')=>{
   const frame=fabricRoll.snapshot(canvas,src,'Image');
   fabricRoll.add(frame,verdict,verdict==='pass'?'Clean':'Hole',.8,
     Promise.resolve({primary,extra:[]}),{boxes:true},['Hole'],[]);
 };
 const marks=Array.from({length:9},(_,i)=>{
   const x=(i%3+.5)/3,y=(Math.floor(i/3)+.5)/3;
   return {box:[x-.03,y-.03,x+.03,y+.03],conf:.93,cls:0};
 });
 add(full,marks);
 add({sx:300,sy:200,sw:300,sh:200},[marks[0]]);
 add(full,[]);
 add(full,[],'pass');
 add(full,[{box:[.28,.12,.48,.18],conf:.7,cls:0}]);
});
await p.waitForSelector('#roll-print:enabled');
const [zones]=await Promise.all([p.waitForEvent('popup'),p.click('#roll-print')]);
await zones.waitForSelector('button:enabled');
await zones.emulateMedia({media:'print'});
const articles=zones.locator('article');
assert.deepEqual(await articles.nth(0).locator('div > b').allTextContents(),[
 'Top left corner','Top center','Top right corner','Middle left','Center','Middle right',
 'Bottom left corner','Bottom center','Bottom right corner'
]);
assert.deepEqual(await articles.nth(0).locator('figure b').allTextContents(),Array.from('123456789'));
assert.equal(await articles.nth(1).locator('div > b').innerText(),'Center');
assert.match(await articles.nth(2).innerText(),/Exact location unconfirmed/);
assert.match(await articles.nth(3).innerText(),/No defect location marked/);
assert.equal(await articles.nth(4).locator('div > b').innerText(),'Top center');
assert(await articles.evaluateAll(nodes=>nodes.every(n=>n.scrollWidth<=n.clientWidth)));
console.log('Passed all nine zones, crop offsets, unlocated and clean frames, and cross-zone box');
await zones.close();
assert.deepEqual(errors,[]);
} finally{await browser.close()}



