import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { download } from '../scripts/download.mjs';

const hash = createHash('sha256').update('model').digest('hex');

async function fixture(t, fetch) {
  const dir = await mkdtemp(join(tmpdir(), 'indra-download-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const dest = join(dir, 'det.onnx');
  const delays = [];
  const request = t.mock.method(globalThis, 'fetch', fetch);
  return { dest, delays, request, run: () => download('https://example.org/det.onnx', dest, hash, ms => delays.push(ms)) };
}

test('retries a gateway timeout and network failure, then reuses verified bytes', async t => {
  let attempt = 0;
  const { run, dest, delays, request } = await fixture(t, async () => {
    if (++attempt === 1) return new Response(null, { status: 504 });
    if (attempt === 2) throw new TypeError('fetch failed');
    return new Response('model');
  });
  await run();
  await run();
  assert.equal(await readFile(dest, 'utf8'), 'model');
  assert.deepEqual(delays, [1000, 2000]);
  assert.equal(request.mock.callCount(), 3);
});

for (const [status, error, calls] of [[504, /504/, 4], [404, /404/, 1], [200, /Checksum mismatch/, 1]]) {
  test(`rejects ${error} without writing unverified bytes`, async t => {
    const { run, dest, request } = await fixture(t, async () => new Response('bad', { status }));
    await assert.rejects(run(), error);
    assert.equal(request.mock.callCount(), calls);
    await assert.rejects(readFile(dest), { code: 'ENOENT' });
  });
}
