import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { basename, resolve } from 'node:path';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';

const run = 'experiments/yolo_hole_localization';
const mode = process.argv[2] || 'before';
const folder = run + '/browser_' + mode;
await mkdir(folder, { recursive: true });
const dataset = JSON.parse(await readFile(run + '/dataset/manifest.json', 'utf8'));
const selections = process.env.YOLO_ONLY_CASES?.split(',').filter(Boolean) ||
  ['test25_0.jpg', 'IMG_7791_04_full.jpg', 'test3_0.jpg', 'test21_0.jpg',
    ...(process.env.YOLO_REVIEW_CASES || '').split(',').filter(Boolean)];
const client = new Client({ name: 'yolo-hole-box-check', version: '1.0.0' });

async function call(name, args) {
  const result = await client.callTool({ name, arguments: args });
  const message = result.content.filter(item => item.type === 'text').map(item => item.text).join('\n');
  if (result.isError) throw new Error(message);
  return message;
}

try {
  await client.connect(new StdioClientTransport({
    command: process.execPath,
    args: ['.playwright-test/node_modules/@playwright/mcp/cli.js', '--browser', 'msedge',
      '--isolated', '--headless', '--viewport-size', '1440x960', '--ignore-roots',
      '--snapshot-mode', 'none', '--image-responses', 'omit',
      '--init-script', resolve('output/greige-playwright-review/camera-off.js')],
    cwd: process.cwd(),
  }));
  await call('browser_navigate', { url: 'http://127.0.0.1:8000/' });
  await call('browser_wait_for', { text: 'Experimental model ready', time: 20 });
  const summary = [];
  for (const [index, filename] of selections.entries()) {
    const row = dataset.find(record => basename(record.image) === filename);
    assert(row);
    await call('browser_click', { target: '#btn-open-image', element: 'Open image button' });
    await call('browser_file_upload', { paths: [resolve(run, 'dataset', row.image)] });
    const path = folder + '/' + filename + '.json';
    await call('browser_evaluate', {
      function: `async () => {
        const deadline = Date.now() + 15000;
        while (!document.querySelector('#viewport-note').textContent.includes(${JSON.stringify(filename)}) ||
               document.querySelector('#verdict-eyebrow').textContent === 'Image opened') {
          if (Date.now() > deadline) throw new Error("Image check timed out");
          await new Promise(resolve => setTimeout(resolve, 80));
        }
        await new Promise(resolve => setTimeout(resolve, 950));
        return {
          enabled: document.querySelector('#opt-boxes').checked,
          captures: document.querySelector('#tally-total').textContent,
          detected: [...document.querySelectorAll('#box-layer .box')].map(box => {
            const [x,y,w,h] = ['left','top','width','height'].map(key => parseFloat(box.style[key])/100);
            return { tag: box.textContent, box: [x,y,x+w,y+h] };
          }),
          modelUrls: performance.getEntriesByType('resource').map(entry => entry.name)
            .filter(url => url.includes('yolo-worker'))
        };
      }`,
      filename: path, format: 'json',
    });
    const state = JSON.parse(await readFile(path, 'utf8'));
    assert.equal(state.enabled, true);
    assert.equal(state.captures, '0');
    await call('browser_evaluate', { function: '() => window.scrollTo(0, 0)' });
    await call('browser_take_screenshot', { filename: folder + '/' + index + '.png', type: 'png', scale: 'css' });
    summary.push({ filename, truth: row.boxes.map(([, box]) => box), ...state });
  }
  await writeFile(folder + '/summary.json', JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary));
} finally { await client.close(); }
