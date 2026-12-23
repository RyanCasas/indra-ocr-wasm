import { cp, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { shakeWasmInProcess } from 'wasmshake';

export async function shakePdfium(input) {
  // Python forwards scalar calls by name, so JS reachability alone misses them.
  const sources = ['src/pdfium.ts'];
  for (const dir of ['python', 'vendor/indra/indra_ocr', 'vendor/indra/tests']) {
    for (const path of await readdir(dir, { recursive: true })) {
      if (path.endsWith('.py')) sources.push(join(dir, path));
    }
  }
  const names = new Set();
  for (const path of sources) {
    const source = await readFile(path, 'utf8');
    for (const name of source.match(/\b(?:FPDF|PDFiumExt|EPDF|FORM_)\w+/g) ?? []) names.add(name);
  }
  // Keep the entire Emscripten ABI (allocator, stack, indirect calls, etc.).
  const exportsList = WebAssembly.Module.exports(new WebAssembly.Module(input))
    .map(({ name }) => name)
    .filter(name => !/^(?:FPDF|PDFiumExt|EPDF|FORM_)/.test(name) || names.has(name));
  const { bytes } = shakeWasmInProcess(input, { exportsList, strictExports: true });
  const kept = new Set(WebAssembly.Module.exports(new WebAssembly.Module(bytes)).map(e => e.name));
  for (const name of exportsList) {
    if (!kept.has(name)) throw new Error(`Missing PDFium export: ${name}`);
  }
  return bytes;
}

export async function preparePdfium() {
  await mkdir('dist/licenses', { recursive: true });
  await cp('node_modules/@embedpdf/pdfium/LICENSE', 'dist/licenses/EMBEDPDF-LICENSE');
  await cp('node_modules/@embedpdf/pdfium/LICENSE.pdfium', 'dist/licenses/PDFIUM-LICENSE');
  const input = await readFile('node_modules/@embedpdf/pdfium/dist/pdfium.wasm');
  const output = await shakePdfium(input);
  await writeFile('assets/pdfium.wasm', output);
  console.log(`WasmShake PDFium: ${input.length} → ${output.length} bytes`);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  await preparePdfium();
}
