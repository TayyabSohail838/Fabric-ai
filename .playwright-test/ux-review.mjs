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
 if(url.host==='localhost:8000' && ['/','/styles.css','/model-source.js','/roll.js','/app.js'].includes(url.pathname)) return r.continue();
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
await p.goto('http://localhost:8000/');
await p.click('.roll summary');
assert(await p.isDisabled('#roll-print'));
await p.waitForSelector('#btn-live[aria-pressed=true]',{timeout:6000});
await p.fill('#roll-start','12.5');
await p.fill('#roll-speed','60');
const info=()=>p.evaluate(()=>({status:document.querySelector('#roll-status').innerText,position:document.querySelector('#roll-position').innerText,record:document.querySelector('#roll-record').innerText,print:!document.querySelector('#roll-print').disabled}));
for(const width of [1440,390,320]){
 await p.setViewportSize({width,height:850});
 console.log(width,await p.evaluate(()=>({page:document.documentElement.scrollWidth,top:document.querySelector('.roll').getBoundingClientRect().top+scrollY,targets:[...document.querySelectorAll('.roll button,.roll summary,.roll select')].map(e=>[e.innerText,e.offsetHeight])})));
 await p.locator('.roll').screenshot({path:'tmp/ux-'+width+'.png'});
}
await p.fill('#roll-speed','0'); await p.click('#roll-record');console.log('zero',await info());
await p.fill('#roll-speed','60'); await p.click('#roll-record');
await p.waitForTimeout(800);await p.click('#btn-live');await p.waitForTimeout(200);console.log('hold',await info());
await p.locator('.roll').screenshot({path:'tmp/ux-hold.png'});
await p.click('#roll-record');await p.waitForSelector('#roll-print:enabled');
const [q]=await Promise.all([p.waitForEvent('popup'),p.click('#roll-print')]);
await q.waitForSelector('button:enabled');
console.log('report',await q.textContent('footer'),await q.evaluate(()=>[innerWidth,document.documentElement.scrollWidth]));
await q.setViewportSize({width:320,height:800}); console.log('320 preview',await q.evaluate(()=>[innerWidth,document.documentElement.scrollWidth]));await q.screenshot({path:'tmp/ux-print.png'});await q.close();
await p.fill('#roll-speed','30'); await p.click('#roll-record');await p.waitForTimeout(300);console.log('resume without camera',await info());
await p.click('#roll-record');await p.click('#btn-live');await p.waitForTimeout(300);
await p.click('#roll-record');await p.waitForTimeout(300);await p.click('#roll-record');await p.waitForTimeout(150);
console.log('resumed',await info());
await p.fill('#roll-speed','');await p.click('#roll-record');console.log('blank resume',await info());await p.evaluate(()=>window.open=()=>null);await p.click('#roll-print');console.log('blocked',await info());
console.log(errors);
}finally{await browser.close()}

