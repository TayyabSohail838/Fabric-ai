import {chromium} from 'playwright';
import assert from 'node:assert/strict';
const b=await chromium.launch({channel:'msedge',headless:true});
try{
 const p=await b.newPage({permissions:[]});
 const base=process.argv[2]||'http://localhost:8000/';
 await p.route('**/*',r=>{
   const u=new URL(r.request().url());
   if(u.pathname==='/cloth.jpg')return r.fulfill({path:'experiments/yolo_hole_localization/dataset/images/test/IMG_7788_full.jpg'});
   if(u.pathname==='/supabase-config.js')return r.fulfill({body:'',contentType:'text/javascript'});
   if(r.request().method()!=='GET'||u.pathname.startsWith('/api/'))return r.abort();
   return r.continue();
 });
 await p.addInitScript(()=>{
  localStorage.setItem('fabric.autoStop',JSON.stringify({on:false}));
  navigator.mediaDevices.enumerateDevices=async()=>[{deviceId:'mock',kind:'videoinput',label:'Sample'}];
  navigator.mediaDevices.getUserMedia=async()=>{
   const img=new Image();img.src='/cloth.jpg';await img.decode();
   const c=document.createElement('canvas');c.width=img.width;c.height=img.height;
   const ctx=c.getContext('2d');
   const render=()=>ctx.drawImage(img,0,0);
   render();setInterval(render,100);
   return c.captureStream(10);
  };
 });
 p.on('pageerror',console.error);
 await p.goto(base);
 await p.waitForSelector('#box-layer .box',{timeout:60000});
 await p.click('.roll summary');
 await p.click('#roll-record');
 await p.waitForTimeout(4500);
 console.log('Current marks',await p.locator('#box-layer .box').allTextContents());
 await p.click('#roll-record');
 await p.waitForSelector('#roll-print:enabled');
 const [q]=await Promise.all([p.waitForEvent('popup'),p.click('#roll-print')]);
 await q.waitForSelector('button:enabled');
 const counts=await q.locator('figure').evaluateAll(fs=>fs.map(f=>f.querySelectorAll('b').length));
 console.log(counts,await q.locator('article').first().innerText());
 assert(counts.length>=2 && counts.every(n=>n>=1));
 const captions=await q.locator('article:has(figure) > div > b').allTextContents();
 assert.equal(captions.filter(x=>x==="Middle right").length,counts.length);
 console.log("Verified Middle right on",counts.length,"frames");
 await q.pdf({preferCSSPageSize:true,path:'tmp/roll-locations-sample.pdf'});
 await q.locator('article').first().screenshot({path:'tmp/roll-mark-test.png'});
}finally{await b.close()}
