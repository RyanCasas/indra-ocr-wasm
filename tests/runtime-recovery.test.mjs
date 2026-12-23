import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const { outputFiles } = await build({
  entryPoints: ['src/index.ts'],
  bundle: true,
  write: false,
  format: 'esm',
  platform: 'node',
  define: { 'import.meta.url': '"https://app.test/index.js"' },
});
const { createIndra } = await import(
  'data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64')
);

function simulate(t, respond) {
  const calls = [];
  globalThis.location = new URL('https://app.test/');
  globalThis.Worker = class {
    postMessage(message, transfer = []) {
      const { id, kind, options, bytes } = structuredClone(message, { transfer });
      if (kind === 'dispose') return;
      if (kind === 'init') this.full = options.fullRuntime;
      const call = { kind, full: this.full, value: bytes && new Uint8Array(bytes)[0] };
      calls.push(call);
      queueMicrotask(() => this.onmessage({ data: { id, kind: 'result', result: [], ...respond(call) } }));
    }
    terminate() {}
  };
  t.after(() => {
    delete globalThis.Worker;
    delete globalThis.location;
  });
  return calls;
}

test('replays a trapped conversion once before the next queued document', async (t) => {
  const calls = simulate(t, ({ kind, full, value }) =>
    kind === 'convert' && !full
      ? { kind: 'error', error: 'RuntimeError: unreachable' }
      : { result: kind === 'init' ? {} : [{ value }] },
  );
  const engine = await createIndra();
  const inputs = [new Uint8Array([5]), new Uint8Array([9])];
  const pages = await Promise.all(inputs.map((input) => engine.convert(input)));
  assert.deepEqual(pages, [[{ value: 5 }], [{ value: 9 }]]);
  assert.deepEqual(
    calls.map((c) => [c.kind, c.full, c.value]),
    [
      ['init', false, undefined],
      ['convert', false, 5],
      ['init', true, undefined],
      ['convert', true, 5],
      ['convert', true, 9],
    ],
  );
  assert.equal(inputs[0][0], 5);
  engine.dispose();
});

test('startup recovery stops after the full runtime fails', async (t) => {
  const calls = simulate(t, () => ({ kind: 'error', error: 'WebAssembly.CompileError' }));
  await assert.rejects(createIndra(), /CompileError/);
  assert.deepEqual(
    calls.map((c) => c.full),
    [false, true],
  );
  await assert.rejects(createIndra({ fullRuntime: true }), /CompileError/);
  assert.deepEqual(
    calls.map((c) => c.full),
    [false, true, true],
  );
});

test('invalid input does not trigger a restart, a trapped page does', async (t) => {
  const calls = simulate(t, ({ kind, full, value }) => {
    if (kind === 'init') return {};
    if (value === 1) return { kind: 'error', error: 'InputError: unreadable image' };
    return { result: full ? [{ source: 'ocr' }] : [{ source: 'error', note: 'RuntimeError: unreachable' }] };
  });
  const engine = await createIndra();
  await assert.rejects(engine.convert(new Uint8Array([1])), /InputError/);
  assert.equal(calls.length, 2);
  assert.deepEqual(await engine.convert(new Uint8Array([2])), [{ source: 'ocr' }]);
  engine.dispose();
});
