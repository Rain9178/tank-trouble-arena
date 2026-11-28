import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const root = process.env.TTA_KILLFIELD_PIN_DIR;
const load = (file) => fs.readFileSync(path.join(root, file));
const source = pathToFileURL(path.join(root, 'viewer/src/hybrid.js'));
const { HybridPolicy } = await import(source);
const bytes = load('viewer/assets/hybrid.bin');
const weights = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
const policy = new HybridPolicy(JSON.parse(load('viewer/assets/hybrid.json')), weights);
const { exports: wasm } = new WebAssembly.Instance(new WebAssembly.Module(load('viewer/kf_engine.wasm')));
const handle = wasm.kf_new(5017, 0);
const samples = [];

try {
  if (wasm.kf_hybrid_schema_version() !== 24 || wasm.kf_hybrid_observation_len() !== 1038) {
    throw new Error('Pinned Killfield browser engine has an unexpected observation schema');
  }
  for (let frame = 0; frame <= 17; frame += 1) {
    if ([0, 1, 4, 8, 13, 17].includes(frame)) {
      for (const side of [0, 1]) {
        const pointer = wasm.kf_hybrid_observation(handle, side);
        const data = new Float32Array(wasm.memory.buffer, pointer, 1038).slice();
        const observation = data.subarray(0, 1028);
        const mask = data.subarray(1028);
        const dodge = data.subarray(1018, 1027);
        samples.push({ observation: Array.from(observation), mask: Array.from(mask),
          logits: Array.from(policy.logits(observation, mask, dodge)), action: policy.act(observation, mask, dodge) });
      }
    }
    // Exercise both empty and populated projectile masks on a fixed source-engine match.
    wasm.kf_set_hybrid_action(handle, 0, frame % 4 === 0 ? 9 : 14);
    wasm.kf_set_hybrid_action(handle, 1, frame % 5 === 0 ? 9 : 10);
    wasm.kf_step(handle);
  }
} finally {
  wasm.kf_free(handle);
}

console.log(JSON.stringify(samples));
