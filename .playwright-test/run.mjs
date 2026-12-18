import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';
import assert from 'node:assert/strict';

const transport = new StdioClientTransport({
  command: process.execPath,
  args: ['.playwright-test/node_modules/@playwright/mcp/cli.js', '--browser', 'msedge', '--isolated', '--viewport-size', '1280x800', ...(process.env.HEADLESS === '1' ? ['--headless'] : [])],
  cwd: process.cwd(),
});
const client = new Client({ name: 'textile-local-sqa', version: '1.0.0' });
await client.connect(transport);
async function call(name, args) {
  const result = await client.callTool({ name, arguments: args });
  const output = result.content?.filter(x => x.type === 'text').map(x => x.text).join('\n') ?? '';
  console.log(`\n--- ${name} ---\n${output.slice(0, 18000)}`);
  if (result.isError) console.log(`${name} reported an error`);
  return output;
}
await call('browser_navigate', { url: 'http://localhost:8000/' });
try { await call('browser_wait_for', { text: 'Experimental model ready', time: 30 }); } catch (error) { console.log('Experimental model did not become ready within 30 seconds'); }
await call('browser_snapshot', {});
await call('browser_click', { target: 'label:has(#opt-grid)', element: 'Locate 3×3 option' });
await call('browser_click', { target: 'label:has(#opt-full)', element: 'Full frame option' });
const state = await call('browser_evaluate', { function: '() => ({title: document.title, grid: document.querySelector("#opt-grid").checked, fullFrame: document.querySelector("#opt-full").checked, modelStatus: document.querySelector("#greige-status").textContent, cameraStatus: document.querySelector("#viewport-note").textContent, captures: document.querySelector("#tally-total").textContent})' });
assert.match(state, /"grid": true/);
assert.match(state, /"fullFrame": true/);
assert.match(state, /Experimental model ready/);
await call('browser_console_messages', { level: 'warning' });
await call('browser_network_requests', { static: false });
const holdMs = Number(process.env.SHOW_FOR_MS || 0);
if (holdMs > 0) await new Promise(resolve => setTimeout(resolve, holdMs));
await client.close();
