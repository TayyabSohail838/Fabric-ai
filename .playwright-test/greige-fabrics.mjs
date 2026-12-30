import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { basename, extname, resolve, sep } from 'node:path';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';

const out = 'output/greige-playwright-review';
const staticRoot = resolve('static');
const reviewRoot = resolve(out);
const firstTest = 'experiments/holes_2026-12-29/dataset/test/hole';
const sqa = 'experiments/holes_2026-12-29_sqa/frames';
const synthetic = 'experiments/holes_2026-12-29_synthetic/dataset/train/weft_bar';
const samples = [
  ['coarse-hole', 'Coarse greige pinhole, close view', 'Hole', 'Mill video', sqa + '/IMG_7791_04_new_detail.jpg'],
  ['coarse-full', 'Same coarse greige pinhole, full frame', 'Hole', 'Mill video', sqa + '/IMG_7791_04_new_full.jpg'],
  ['fine-hole', 'Pale, fine-weave pinhole', 'Hole', 'Mill photo', firstTest + '/IMG_7789_66_0.jpg'],
  ['frayed-hole', 'Greige fabric with a frayed opening', 'Hole', 'Mill video', firstTest + '/IMG_7792_06_96_0.jpg'],
  ['coarse-clean', 'Coarse greige clean patch', 'Clean', 'Mill video', sqa + '/IMG_7792_07_new_clean.jpg'],
  ['gray-clean', 'Gray woven clean reference', 'Clean', 'AFID archive', 'data/greige_afid_split/test/defect_free/2608691-202020u_0001_000_01.jpg'],
  ['oil-stain', 'Greige oil stain reference', 'Oil stain', 'Fabric archive', 'data/greige_real_extra/test/oil_stain/seg_00001.jpg'],
  ['neps', 'Gray weave with a nep', 'Neps', 'AITEX archive', 'data/greige_real_extra/test/neps/aitex_00001.jpg'],
  ['weft-bar', 'Weft bar on pale greige', 'Weft bar', 'Synthetic control', synthetic + '/hard_weft_bar_0095.jpg'],
];

const mime = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.jpeg': 'image/jpeg', '.jpg': 'image/jpeg', '.png': 'image/png', '.json': 'application/json' };
const served = new Set();
const server = createServer(async (request, response) => {
  const pathname = new URL(request.url, 'http://localhost').pathname;
  if (pathname === '/supabase-config.js') {
    return response.writeHead(200, { 'Content-Type': mime['.js'] }).end('');
  }
  const review = pathname.startsWith('/_review/');
  const folder = review ? reviewRoot : staticRoot;
  const relative = review ? pathname.slice('/_review/'.length) : pathname.slice(1);
  const file = resolve(folder, relative || 'index.html');
  if (!file.startsWith(folder + sep)) return response.writeHead(403).end();
  try {
    const data = await readFile(file);
    served.add(pathname);
    response.writeHead(200, { 'Content-Type': mime[extname(file)] || 'application/octet-stream' }).end(data);
  } catch {
    response.writeHead(404).end();
  }
});

await mkdir(resolve(out, 'fixtures'), { recursive: true });
await mkdir(resolve(out, 'screenshots'), { recursive: true });
for (const [id, , , , source] of samples) {
  await copyFile(source, resolve(out, 'fixtures', id + '.jpg'));
}
await writeFile(resolve(out, 'camera-off.js'), `
  if (navigator.mediaDevices) {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('Browser test', 'NotFoundError'); };
  }
`);
await new Promise(done => server.listen(0, '127.0.0.1', done));
const local = 'http://127.0.0.1:' + server.address().port;
const client = new Client({ name: 'greige-fabric-review', version: '1.0.0' });

async function call(name, args) {
  const result = await client.callTool({ name, arguments: args });
  const message = result.content.filter(item => item.type === 'text').map(item => item.text).join('\n');
  if (result.isError) throw new Error(name + ': ' + message);
  return message;
}

async function readPage(fn, filename) {
  await call('browser_evaluate', { function: fn, filename, format: 'json' });
  return JSON.parse(await readFile(resolve(filename), 'utf8'));
}

function escape(value) {
  return String(value).replace(/[&<>"']/g, char =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
}

try {
  await client.connect(new StdioClientTransport({
    command: process.execPath,
    args: ['.playwright-test/node_modules/@playwright/mcp/cli.js', '--browser', 'msedge',
      '--isolated', '--viewport-size', '1440x960', '--snapshot-mode', 'none',
      '--image-responses', 'omit', '--ignore-roots', '--init-script', resolve(out, 'camera-off.js'),
      ...(process.env.HEADLESS === '1' ? ['--headless'] : [])],
    cwd: process.cwd(),
  }));
  await call('browser_navigate', { url: local + '/' });
  await call('browser_evaluate', { function: `async () => {
    const end = Date.now() + 45000;
    while (document.querySelector('#btn-open-image').disabled ||
      !document.querySelector('#greige-status').textContent.includes('Experimental model ready')) {
      if (Date.now() > end) throw new Error('Models did not load: ' + document.querySelector('#viewport-note').textContent);
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    return true;
  }` });
  const results = [];
  for (const [id, title, expected, origin, source] of samples) {
    const image = resolve(out, 'fixtures', id + '.jpg');
    await call('browser_click', { target: '#btn-open-image', element: 'Open image button' });
    await call('browser_file_upload', { paths: [image] });
    const state = await readPage(`async () => {
      const expected = ${JSON.stringify(basename(image))};
      const end = Date.now() + 15000;
      while (!document.querySelector('#viewport-note').textContent.includes(expected) ||
        document.querySelector('#verdict-eyebrow').textContent === 'Image opened' ||
        !document.querySelector('#greige-hole .bar__val').textContent.endsWith('%')) {
        if (Date.now() > end) throw new Error('Missing predictions for ' + expected);
        await new Promise(resolve => setTimeout(resolve, 50));
      }
      const top = selector => Array.from(document.querySelectorAll(selector), row => ({
        label: row.querySelector('.bar__name').textContent,
        score: parseFloat(row.querySelector('.bar__val').textContent)
      })).sort((a,b) => b.score - a.score).slice(0, 3);
      return {
        verdict: document.querySelector('#verdict-eyebrow').textContent,
        shown: document.querySelector('#verdict-label').textContent,
        main: top('#bars .bar:not(.bar--unscored)'), greige: top('#bars .bar--unscored'),
        model: document.querySelector('#greige-model').value,
        full: document.querySelector('#opt-full').checked,
        captures: document.querySelector('#tally-total').textContent
      };
    }`, out + '/state-' + id + '.json');
    assert.equal(state.model, 'holes');
    assert.equal(state.full, true);
    assert.equal(state.captures, '0');
    assert([...state.main, ...state.greige].every(row => Number.isFinite(row.score)));
    const screenshot = 'screenshots/' + id + '.png';
    await call('browser_take_screenshot', { type: 'png', filename: out + '/' + screenshot, scale: 'css' });
    results.push({ id, title, expected, origin, source, screenshot, ...state });
    console.log(id, 'expected', expected, 'main', state.shown, 'greige', state.greige[0].label);
  }
  assert([...served].some(url => url.startsWith('/fabric_model.onnx')));
  assert([...served].some(url => url.startsWith('/greige_holes_20261229.onnx')));
  await writeFile(resolve(out, 'results.json'), JSON.stringify({ results, modelFiles: [...served]
    .filter(url => url.endsWith('.onnx')) }, null, 2));
  const cards = results.map(item => `
    <article>
      <h2>${escape(item.title)}</h2>
      <p>${escape(item.origin)} · Reference <strong>${escape(item.expected)}</strong></p>
      <a href="${item.screenshot}"><img src="${item.screenshot}" alt="App screenshot for ${escape(item.title)}"></a>
      <dl>
        <div><dt>Main verdict</dt><dd>${escape(item.shown)}</dd></div>
        <div><dt>Greige top score</dt><dd>${escape(item.greige[0].label)} · ${item.greige[0].score}%</dd></div>
      </dl>
    </article>`).join('');
  await writeFile(resolve(out, 'index.html'), `<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Greige fabric browser review</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: clamp(1rem, 4vw, 3rem); background: #eef0ed; color: #17251e;
    font: 16px/1.5 system-ui, sans-serif; }
  main { max-width: 1240px; margin: auto; }
  h1 { margin: 0 0 .3rem; font-size: clamp(2rem, 5vw, 3rem); letter-spacing: -.04em; }
  .intro { margin: 0 0 1.6rem; color: #405448; }
  section { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(360px, 100%), 1fr)); gap: 1rem; }
  article { background: #fff; border: 1px solid #d1dad3; border-radius: 12px; padding: 1rem; min-width: 0; }
  h2 { font-size: 1.12rem; line-height: 1.3; margin: 0 0 .35rem; }
  p { margin: 0 0 .75rem; }
  img { display: block; width: 100%; border-radius: 6px; border: 1px solid #d1dad3; }
  dl { display: flex; gap: 1.5rem; flex-wrap: wrap; margin: .75rem 0 0; }
  dt { color: #405448; font-size: .82rem; }
  dd { margin: 0; font-weight: 650; }
</style>
<main><h1>Greige fabric browser review</h1>
<p class="intro">Nine inputs tested in Microsoft Edge with Playwright MCP. Select any screenshot to see the full app.</p>
<section>${cards}</section></main></html>`);
  await call('browser_navigate', { url: local + '/_review/' });
  await call('browser_take_screenshot', { type: 'png', filename: out + '/review.png', scale: 'css' });
  console.log('Review ready', resolve(out, 'index.html'));
  const hold = Math.min(Number(process.env.SHOW_FOR_MS || 0), 60000);
  if (hold > 0) await new Promise(done => setTimeout(done, hold));
} finally {
  await client.close();
  server.close();
}
