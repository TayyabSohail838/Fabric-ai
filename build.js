const fs = require('fs');
const path = require('path');

// Only publish approved browser exports.
const privateModels = process.argv.includes('--private');
const models = [
  "fabric_model.onnx",
  "fabric_yolo.onnx",
  "fabric_yolo_multi.onnx",
  "fabric_yolo_holes.onnx",
  "greige_16.onnx",
  "greige_holes_20261229.onnx",
  "greige_img7289_50.onnx",
  "greige_yolo_13.onnx",
  "pinhole_camera.onnx",
  "pinhole_peak.onnx",
  "spot_review.onnx"
];
const source = path.join(__dirname, 'static');
const output = path.join(__dirname, 'dist');
fs.mkdirSync(output, {recursive: true});
const assets = ['app.js', 'roll.js', 'styles.css', 'model-source.js', 'greige-worker.js',
  'greige-yolo-worker.js', 'pinhole-worker.js', 'yolo-worker.js'];
if (privateModels) {
  for (const name of models) fs.rmSync(path.join(output, name), {force: true});
} else {
  assets.push(...models);
}
for (const name of fs.readdirSync(output)) {
  if (![...assets, 'index.html', 'supabase-config.js'].includes(name)) {
    throw new Error('Unexpected deployment file in dist: ' + name);
  }
}
for (const name of assets) fs.copyFileSync(path.join(source, name), path.join(output, name));
const html = fs.readFileSync(path.join(source, 'index.html'), 'utf8');
const hosted = html.replace('<html ', privateModels ? '<html data-hosted data-private-models ' : '<html data-hosted ');
if (html === hosted) throw new Error('Could not mark static hosting');
fs.writeFileSync(path.join(output, 'index.html'), hosted);
const target = path.join(output, 'supabase-config.js');
const url = process.env.SUPABASE_URL;
const anonKey = process.env.SUPABASE_ANON_KEY;

if (url && anonKey) {
  const content = `/* Generated during build from environment variables */
window.FABRIC_SUPABASE = {
  url: ${JSON.stringify(url)},
  anonKey: ${JSON.stringify(anonKey)},
  table: "captures",
  bucket: "fabric-captures",
};
`;
  fs.writeFileSync(target, content, 'utf8');
  console.log('[build] Generated dist/supabase-config.js from environment variables.');
} else {
  fs.writeFileSync(target, '');
  console.log('[build] SUPABASE_URL / SUPABASE_ANON_KEY not set in environment.');
}
