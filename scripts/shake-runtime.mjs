import { shakeWasmInProcess } from 'wasmshake';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';

export function shakeRuntime(name, input, { sha256, profile }) {
  if (sha256 !== createHash('sha256').update(input).digest('hex')) throw new Error('Stale trace for ' + name);
  const original = new WebAssembly.Module(input);
  const exportsList = WebAssembly.Module.exports(original).map((e) => e.name);
  const { bytes, report } = shakeWasmInProcess(input, {
    profile,
    exportsList,
    strictExports: true,
    keepImports: true,
    stripCustom: false,
  });
  console.log(`WasmShake ${name}: ${input.length} → ${bytes.length} bytes`);
  const mod = new WebAssembly.Module(bytes);
  assert.ok(report.profileApplied && bytes.length < input.length);
  if (name === 'pyodide.asm.wasm') {
    // Missing direct calls can trap on input-dependent Python control flow.
    assert.equal(report.profileFoldedColdCalls, 0);
    assert.equal(report.profileTruncatedTails, 0);
  }
  assert.deepEqual(WebAssembly.Module.exports(mod), WebAssembly.Module.exports(original));
  assert.deepEqual(WebAssembly.Module.imports(mod), WebAssembly.Module.imports(original));
  assert.deepEqual(
    WebAssembly.Module.customSections(mod, 'dylink.0'),
    WebAssembly.Module.customSections(original, 'dylink.0'),
  );
  return bytes;
}
