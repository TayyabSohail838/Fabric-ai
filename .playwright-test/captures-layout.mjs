import {chromium} from 'playwright';
import assert from 'node:assert/strict';
const b=await chromium.launch({channel:'msedge',headless:true});
try {
 const p=await b.newPage({permissions:[]});
 const url=process.argv[2]||'http://localhost:8000/';
 await p.route('**/*',r=>{
   const u=new URL(r.request().url());
   if(u.origin===new URL(url).origin && ['/','/styles.css','/model-source.js','/roll.js','/app.js'].includes(u.pathname))return r.continue();
   return r.abort();
 });
 await p.goto(url);
 await p.waitForSelector('#greige-model');
 await p.waitForSelector('.stop__class-options label');
 await p.waitForSelector('.controls');
 for(const width of [1448,1855,1280,1024,921,920,720,390,320]){
  await p.setViewportSize({width,height:840});
  for(const open of [false,true]){
   const m=await p.evaluate(open=>{
    document.querySelector('.roll').open=open;
    document.querySelector('#cloud-note').hidden=false;
    const rect=s=>document.querySelector(s).getBoundingClientRect();
    const a=rect('.controls'),c=rect('.log'),r=rect('.readout');
    return {gap:c.top-(innerWidth>920?a.bottom:r.bottom),overlap:innerWidth>920&&c.right>r.left,overflow:document.documentElement.scrollWidth-innerWidth};
   },open);
   console.log(width,open,m);
   assert.equal(m.gap,14);
   assert(!m.overlap && m.overflow===0);
   if(width===1448&&!open){
    await p.evaluate(()=>scrollBy(0,document.querySelector('.controls').getBoundingClientRect().top-12));
    await p.screenshot({path:'tmp/captures-gap.png'});
   }
  }
 }
} finally {await b.close()}
