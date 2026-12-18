import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';
import { resolve } from 'node:path';
import assert from 'node:assert/strict';

const transport = new StdioClientTransport({
  command: process.execPath,
  args: ['.playwright-test/node_modules/@playwright/mcp/cli.js', '--browser', 'msedge', '--isolated', '--viewport-size', '1280x800', ...(process.env.HEADLESS === '1' ? ['--headless'] : [])],
  cwd: process.cwd(),
});
const client = new Client({ name: 'textile-preview-test', version: '1.0.0' });
await client.connect(transport);
async function call(name, args) {
  const response = await client.callTool({ name, arguments: args });
  const output = response.content?.filter(x => x.type === 'text').map(x => x.text).join('\n') ?? '';
  console.log(`\n--- ${name} ---\n${output.slice(0, 5000)}`);
  if (response.isError) throw Error(`${name} failed`);
  return output;
}
await call('browser_navigate', { url: 'http://localhost:8002/' });
await call('browser_snapshot', {});
for (const name of ['opening_frame020.jpg', 'opening_edge_frame020.jpg', 'plain_frame020.jpg']) {
  console.log(`\nTesting ${name}`);
  await call('browser_click', { target: '#file', element: 'Image file picker' });
  await call('browser_file_upload', { paths: [resolve('.playwright-test/crops', name)] });
  await call('browser_snapshot', {});
  const result = await call('browser_evaluate', { function: '() => ({status: document.querySelector("#status").textContent, top: [...document.querySelectorAll("#results li")].slice(0,3).map(x=>x.textContent), image: document.querySelector("#preview").src.startsWith("blob:")})' });
  assert.match(result, /"image": true/);
  assert.match(result, /"top": \[/);
}
await call('browser_console_messages', { level: 'warning' });
await call('browser_network_requests', { static: false });
const holdMs = Number(process.env.SHOW_FOR_MS || 0);
if (holdMs > 0) await new Promise(resolve => setTimeout(resolve, holdMs));
await client.close();
