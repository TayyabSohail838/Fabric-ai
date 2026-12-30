// Smoke-test local image inference in the actual browser worker without logging captures.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { basename, extname, resolve, sep } from 'node:path';
import { chromium } from 'playwright';

const root = resolve('static');
const classes = JSON.parse(await readFile('experiments/greige_15_img7289_50_preserve/classes.json', 'utf8'));
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.onnx': 'application/octet-stream' };
const served = [];
let simulateFailure = false;
const server = createServer(async (req, res) => {
  const { pathname } = new URL(req.url, 'http://localhost/');
  const path = resolve(root, '.' + (pathname === '/' ? '/index.html' : pathname));
  if (!path.startsWith(root + sep)) return res.writeHead(403).end();
  if (pathname === '/supabase-config.js') return res.writeHead(200, {'Content-Type': types['.js']}).end('');
  if (simulateFailure && pathname === '/greige_img7289_50.onnx') return res.writeHead(503).end();
  try {
    const body = await readFile(path);
    served.push(req.url);
    res.writeHead(200, { 'Content-Type': types[extname(path)] }).end(body);
  } catch { res.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
let browser;
try {
  browser = await chromium.launch({channel: 'msedge', headless: true});
  const page = await browser.newPage({viewport: {width: 1280, height: 800}});
  // Keep this test independent of the operator's real camera and permissions.
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('Test', 'NotFoundError'); };
  });
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  page.on('requestfailed', req => console.log('Request failed', req.url(), req.failure()));
  await page.goto('http://127.0.0.1:' + server.address().port + '/');
  await page.getByText('Experimental model ready', {exact: false}).waitFor({timeout: 60000});
  await page.selectOption('#greige-model', 'img7289');
  await page.getByText('Experimental model ready', {exact: false}).waitFor({timeout: 60000});
  const bars = page.locator('#bars .bar--unscored');
  assert.deepEqual(await bars.evaluateAll(rows => rows.map(row => row.id.slice(7))), classes);
  assert.equal(await page.locator('#bars .bar:not(.bar--unscored)').count(), 6);
  await page.locator('#btn-open-image:not([disabled])').waitFor();
  async function inspect(path, label) {
    await page.locator('#image-file').setInputFiles(resolve(path));
    await page.waitForFunction(filename => {
      const image = document.querySelector('#opened-image');
      return image.complete && document.querySelector('#viewport-note').textContent.includes(filename) &&
        document.querySelector('#greige-hole .bar__val').textContent.endsWith('%') &&
        document.querySelector('#verdict-eyebrow').textContent !== 'Image opened';
    }, basename(path));
    const scores = (await bars.locator('.bar__val').allTextContents()).map(parseFloat);
    assert(scores.every(p => p >= 0 && p <= 100));
    assert(Math.abs(scores.reduce((a,b) => a+b) - 100) < 1);
    console.log(label, classes[scores.indexOf(Math.max(...scores))], Math.max(...scores));
  }
  for (const label of classes) {
    const path = label === 'defect_free' ? 'data/synthetic_img7289/train/defect_free/img7289_0000.jpg'
      : 'data/synthetic_img7289_50/train/' + label + '/' + label + '_img7289_001.jpg';
    await inspect(path, label);
  }
  assert.equal(await page.locator('#tally-total').textContent(), '0');
  assert(served.some(path => path.startsWith('/greige_img7289_50.onnx')));
  const values = () => bars.locator('.bar__val').allTextContents();
  const verdict = () => page.locator('#bars .bar:not(.bar--unscored) .bar__val').allTextContents();
  const loaded = () => page.waitForFunction(() =>
    document.querySelector('#greige-hole .bar__val').textContent.endsWith('%') &&
    document.querySelector('#verdict-eyebrow').textContent !== 'Image opened');
  const full = await values();
  const mainFull = await verdict();
  const checkSquare = async () => {
    const box = await page.locator('#aperture').boundingBox();
    const viewport = await page.locator('#viewport').boundingBox();
    assert(Math.abs(box.width - box.height) < 1 && Math.abs(box.width - Math.min(viewport.width, viewport.height)) < 4,
      'Full frame should include the complete square image');
  };
  await checkSquare();
  await page.locator('label:has(#opt-full)').click();
  await page.waitForFunction(previous => {
    const values = Array.from(document.querySelectorAll('.bar--unscored .bar__val'), el => el.textContent);
    return values.every(v => v.endsWith('%')) && values.some((v,i) => v !== previous[i]);
  }, full, {timeout: 8000}).catch(() => { throw Error('Stale greige scores after changing Full frame'); });
  await loaded();
  assert.notDeepEqual(await verdict(), mainFull, 'Main classifier must also rescan the changed area');
  await page.locator('label:has(#opt-full)').click();
  await loaded();
  assert.deepEqual(await values(), full);
  assert.deepEqual(await verdict(), mainFull);
  if (process.argv.includes('--clip')) {
    for (const crop of ['opening','opening_edge','plain']) {
      await inspect('.playwright-test/crops/' + crop + '_frame020.jpg', crop);
    }
    await inspect('real_greige_samples/IMG_7289_2026-12-17/frames_unreviewed/frame_020.jpg','portrait');
    const box = await page.locator('#aperture').boundingBox();
    assert(Math.abs(box.width / box.height - 9 / 16) < 0.002);
    await page.locator('label:has(#opt-full)').click();
    await loaded();
    const center = await page.locator('#aperture').boundingBox();
    assert(Math.abs(center.width - center.height) < 1 && center.width < box.width);
    await page.locator('label:has(#opt-full)').click();
    await loaded();
    await inspect('data/synthetic_img7289_50/train/crease_mark/crease_mark_img7289_001.jpg','reopened');
    assert.deepEqual(await values(), full);
  }
  console.log('Full frame / center / full frame rescoring passed');
  await page.locator('label:has(#opt-grid)').click();
  await loaded();
  assert.equal(await page.locator('#tile-grid .tile:visible').count(), 9);
  await page.locator('label:has(#opt-grid)').click();
  await loaded();
  await page.setViewportSize({width:390,height:844});
  await checkSquare();
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  console.log('Grid and mobile geometry passed');
  await page.selectOption('#greige-model', 'original');
  await loaded();
  assert.deepEqual(await verdict(), mainFull);
  assert.notDeepEqual(await values(), full);
  simulateFailure = true;
  await page.selectOption('#greige-model', 'img7289');
  await page.getByText('Experimental scores unavailable', {exact:false}).waitFor();
  assert((await values()).every(value => value === 'Unavailable'));
  assert.deepEqual(await verdict(), mainFull);
  simulateFailure = false;
  await page.selectOption('#greige-model', 'original');
  await loaded();
  await page.selectOption('#greige-model', 'img7289');
  await loaded();
  assert.deepEqual(await values(), full);
  assert.deepEqual(await verdict(), mainFull);
  assert.equal(await page.locator('#tally-total').textContent(), '0');
  assert.deepEqual(errors, []);
  console.log('Load failure isolation, recovery and zero captures passed');
  console.log('Model requests', served.filter(p => p.includes('greige') && p.includes('.onnx')));
} finally {
  await browser?.close();
  server.close();
}
