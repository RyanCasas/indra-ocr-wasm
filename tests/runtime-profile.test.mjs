import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { shakeRuntime } from '../scripts/shake-runtime.mjs';

const profiles = JSON.parse(await readFile('assets/profiles.json', 'utf8'));
for (const [dir, name] of [
  ['pyodide', 'pyodide.asm.wasm'],
  ['onnxruntime-web/dist', 'ort-wasm-simd-threaded.asyncify.wasm'],
]) {
  test(`pinned profile reduces ${name} and rejects stale inputs`, async () => {
    const input = await readFile(`node_modules/${dir}/${name}`);
    const trace = profiles[name];
    assert.throws(() => shakeRuntime(name, input.subarray(1), trace), /Stale trace/);
    const bytes = shakeRuntime(name, input, trace);
    assert.ok(bytes.length < input.length);
    assert.ok(WebAssembly.validate(bytes));
  });
}
