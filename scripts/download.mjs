import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { setTimeout } from 'node:timers/promises';

async function fetchBytes(url, wait) {
  for (let attempt = 0; ; attempt++) {
    let error;
    try {
      const response = await fetch(url);
      if (response.ok) return new Uint8Array(await response.arrayBuffer());
      await response.body?.cancel();
      error = new Error(`${url}: ${response.status}`);
      if (![408, 429, 500, 502, 503, 504].includes(response.status)) throw error;
    } catch (cause) {
      // Node fetch reports network errors and interrupted bodies as TypeErrors.
      if (!(cause instanceof TypeError)) throw cause;
      error = cause;
    }
    if (attempt === 3) throw error;
    const delay = 1000 * 2 ** attempt;
    console.warn(`${error.message}. Retrying ${url} in ${delay} ms`);
    await wait(delay);
  }
}

export async function download(url, dest, sha256, wait = setTimeout) {
  if (!/^[a-f0-9]{64}$/.test(sha256 ?? '')) throw new Error(`Missing SHA-256 for ${dest}`);
  try {
    const existing = await readFile(dest);
    if (createHash('sha256').update(existing).digest('hex') === sha256) return;
  } catch { /* first download */ }
  console.log(`Downloading ${dest}`);
  const bytes = await fetchBytes(url, wait);
  if (createHash('sha256').update(bytes).digest('hex') !== sha256) throw new Error(`Checksum mismatch: ${dest}`);
  await writeFile(dest, bytes);
}
