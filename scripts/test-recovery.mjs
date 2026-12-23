import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { serve } from './serve.mjs';

let fault;
const server = await serve(0, {
  transform(path, data) {
    if (fault === 'pyodide' && path === '/runtime/pyodide/pyodide.asm.wasm') return Buffer.from('broken');
    if (fault === 'startup' && path === '/runtime/ort/ort-wasm-simd-threaded.asyncify.wasm')
      return Buffer.from('broken');
    if ((fault === 'conversion' || fault === 'async') && path === '/dist/runtime.worker.js') {
      // Throw a genuine WASM trap on the first worker only.
      const asyncTrap = fault === 'async';
      fault = null;
      return Buffer.from(`${data}
      const originalHandler = self.onmessage;
      self.onmessage = event => {
        if (event.data.kind === 'convert') {
          const mod = new WebAssembly.Module(new Uint8Array([0,97,115,109,1,0,0,0,1,4,1,96,0,0,3,2,1,0,7,5,1,1,102,0,0,10,5,1,3,0,0,11]));
          const trap = new WebAssembly.Instance(mod).exports.f;
          if (${asyncTrap}) Promise.resolve().then(trap);
          else trap();
          return;
        }
        originalHandler(event);
      };`);
    }
    return data;
  },
});
const browser = await chromium.launch();
try {
  for (const stage of ['pyodide', 'startup', 'conversion', 'async']) {
    fault = stage;
    const page = await browser.newPage();
    const requests = [];
    page.on('request', (r) => requests.push(new URL(r.url()).pathname));
    await page.goto(`http://localhost:${server.address().port}/tests/browser.html`);
    const result = await page.evaluate(async () => {
      const { createIndra } = await import('/dist/index.js');
      const engine = await createIndra({ variant: 'tiny', backend: 'wasm' });
      try {
        const input = await (await fetch('/tests/fixtures/scan.png')).arrayBuffer();
        const results = await Promise.all([engine.convert(input), engine.convert(input)]);
        return results.map((pages) => pages[0].text);
      } finally {
        engine.dispose();
      }
    });
    assert.ok(result[0] && result[0] === result[1]);
    assert.equal(requests.filter((p) => p.startsWith('/runtime/full/') && p.endsWith('.wasm')).length, 2);
    console.log(stage, 'recovered');
    await page.close();
  }
} finally {
  await browser.close();
  server.close();
}
