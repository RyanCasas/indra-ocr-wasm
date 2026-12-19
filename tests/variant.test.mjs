import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const { outputFiles } = await build({ entryPoints: ['src/index.ts'], bundle: true,
  write: false, format: 'esm', platform: 'node', define: { 'import.meta.url': '"https://app.test/index.js"' } });
const { createIndra } = await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64'));

test('invalid variants and Tiny math fail before starting a worker', async () => {
  await assert.rejects(createIndra({ variant: 'other' }), /Invalid variant/);
  await assert.rejects(createIndra({ variant: 'tiny', math: true }), /tiny.*math/);
});

test('each variant uses its own manifest directory unless modelURL overrides it', async () => {
  globalThis.location = new URL('https://app.test/demo/');
  let config;
  globalThis.Worker = class {
    postMessage({ kind, options, id }) {
      if (kind === 'init') {
        config = options;
        this.onmessage({ data: { id, kind: 'result', result: {} } });
      }
    }
    terminate() {}
  };
  for (const [options, expected] of [
    [{}, '/models/'],
    [{ variant: 'default', math: true }, '/models/'],
    [{ variant: 'tiny' }, '/models/tiny/'],
    [{ variant: 'tiny', modelURL: 'custom' }, '/demo/custom/'],
  ]) {
    const engine = await createIndra(options);
    assert.equal(config.variant, options.variant ?? 'default');
    assert.equal(config.modelURL, 'https://app.test' + expected);
    engine.dispose();
  }
});
