import { loadPyodide, type PyodideInterface } from 'pyodide';
import { createPdfium } from './pdfium';
import { InferenceClient } from './inference-client';

let py: PyodideInterface;
let inferenceWorker: Worker;
let inference: InferenceClient;
let sequence = Promise.resolve();

// A trap in an asynchronous callback can escape handle() without settling
// the request. Tell the owner to discard this worker and replay the input.
self.addEventListener('unhandledrejection', event => {
  if (event.reason instanceof WebAssembly.RuntimeError) {
    event.preventDefault();
    self.postMessage({ kind: 'fatal', error: String(event.reason) });
  }
});

function progress(message: string) { self.postMessage({ kind: 'progress', message }); }
async function get(url: string): Promise<Uint8Array<ArrayBuffer>> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (${res.status}): ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}
async function init(options: any) {
  const runtimeURL = options.runtimeURL;
  const binaries = options.fullRuntime ? new URL('full/', runtimeURL).href : runtimeURL;
  progress('Loading Python, NumPy and OpenCV WebAssembly');
  // Pyodide 314 logs streaming instantiation failures without rejecting its
  // loader promise. Bound startup so a broken module can trigger recovery.
  const loading = loadPyodide({ indexURL: new URL('pyodide/', binaries).href,
    lockFileURL: new URL('pyodide/pyodide-lock.json', runtimeURL).href,
    stdLibURL: new URL('pyodide/python_stdlib.zip', runtimeURL).href,
    stdout: (message: string) => self.postMessage({ kind: 'stdout', message }),
    stderr: (message: string) => self.postMessage({ kind: 'stderr', message }) });
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    py = await Promise.race([loading, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('Pyodide startup timed out')), 60_000);
    })]);
  } finally { clearTimeout(timer); }
  await py.loadPackage(['numpy', 'opencv-python']);
  const manifest = JSON.parse(new TextDecoder().decode(await get(new URL('python/manifest.json', runtimeURL).href)));
  for (const name of manifest.files as string[]) {
    const path = `/app/${name}`;
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf('/')));
    py.FS.writeFile(path, await get(new URL(`python/${name}`, runtimeURL).href));
  }
  py.FS.mkdirTree('/models');
  // Metadata and n-gram tables live in Python; ONNX weights stay in the ORT worker.
  const modelManifest = JSON.parse(new TextDecoder().decode(await get(new URL('manifest.json', options.modelURL).href)));
  const files: string[] = modelManifest.files.filter((f: string) => options.math || !f.startsWith('math'));
  // Manifests prepared before variant support contain the default models.
  if ((modelManifest.variant ?? 'default') !== options.variant) {
    throw new Error(`Model manifest does not match variant '${options.variant}'. Check modelURL.`);
  }
  const required = ['det.onnx', 'rec.onnx', 'order.onnx', 'orient.onnx',
    'tsr_rel.onnx', 'tsr_split.onnx', 'meta.json', 'table_verify.json'];
  if (options.variant === 'default') required.push('script.onnx', 'rec_cjk.onnx', 'rec_rtl.onnx',
    'rec_world.onnx', 'rec_hw.onnx', 'hw.onnx', 'rotcls.onnx', 'tsr_refine.onnx',
    'lm.npz', 'lm_cjk.npz', 'lm_world.npz');
  if (options.math) required.push('mathcls.onnx', 'math_enc.onnx', 'math_dec_init.onnx',
    'math_dec_step_kv.onnx', 'math_meta.json', 'math_accept.json', 'math_gate.json',
    'math_span.onnx', 'math_span.json', 'math_span_img.onnx', 'math_span_img.json');
  for (const name of required) if (!files.includes(name)) throw new Error(`Model manifest lacks ${name}`);
  for (const name of files) {
    let bytes = new Uint8Array();
    if (name.endsWith('.json') || name.endsWith('.npz')) {
      bytes = await get(new URL(name, options.modelURL).href);
      const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
        .map(n => n.toString(16).padStart(2, '0')).join('');
      if (modelManifest.sha256[name] !== hash) throw new Error(`Model checksum mismatch: ${name}`);
    }
    py.FS.writeFile(`/models/${name}`, bytes);
  }
  progress('Loading PDFium and ONNX models');
  const pdfium = await createPdfium(new URL('pdfium.wasm', runtimeURL).href);
  inferenceWorker = new Worker(new URL('./inference.worker.js', import.meta.url), { type: 'module' });
  const metadata = await new Promise<{
    inputs: Record<string, string[]>;
    outputs: Record<string, string[]>;
    inputMeta?: Record<string, { name: string; shape?: (number | string)[] }[]>;
    modelMeta?: Record<string, Record<string, string>>;
  }>((resolve, reject) => {
    inferenceWorker.onerror = e => reject(new Error(e.message));
    inferenceWorker.onmessage = ({ data }) => {
      if (data.kind === 'progress') { progress(data.message); return; }
      if (data.kind === 'ready') resolve(data);
      else reject(new Error(data.error));
    };
    inferenceWorker.postMessage({ kind: 'init', backend: options.backend, runtimeURL: new URL('ort/', binaries).href,
      modelURL: options.modelURL, sha256: modelManifest.sha256, models: files.filter(f => f.endsWith('.onnx')) });
  });
  inference = new InferenceClient(inferenceWorker, options.inferenceTimeoutMs, options.responseBytes, progress);
  // Python yields at inference calls, allowing ordinary worker messages to
  // resolve the promise. No shared memory or synchronous waits are needed.
  py.registerJsModule('indra_bridge', {
    pdfium, input_names: new Map(Object.entries(metadata.inputs)),
    output_names: new Map(Object.entries(metadata.outputs)),
    input_meta: new Map(Object.entries(metadata.inputMeta ?? {})),
    model_meta: new Map(Object.entries(metadata.modelMeta ?? {})),
    inference(model: string, feed: unknown, outputs: unknown) {
      return inference.run(model, feed, outputs);
    },
  });
  py.runPython("import sys; sys.path.insert(0, '/app')");
  const entry = py.pyimport('browser_entry');
  try {
    entry.configure(JSON.stringify({ mode: options.mode ?? 'auto', dpi: options.dpi ?? 200,
      pdf_order: options.pdfOrder ?? true, image_ocr: options.imageOcr ?? true,
      furniture: options.furniture ?? false, math: options.math ?? false,
      variant: options.variant, words: options.words ?? false }));
  } finally { entry.destroy(); }
  return { upstream: manifest.upstream, models: modelManifest.revision };
}

async function handle(data: any) {
  try {
    let result;
    if (data.kind === 'init') result = await init(data.options);
    else if (data.kind === 'convert') {
      const path = `/input-${data.id}`; // content sniffing, never trust a file extension
      py.FS.writeFile(path, new Uint8Array(data.bytes));
      const entry = py.pyimport('browser_entry');
      try { result = JSON.parse(await entry.convert(path, JSON.stringify(data.options))); }
      finally { entry.destroy(); py.FS.unlink(path); }
    } else if (data.kind === 'test') {
      // Test-only dependencies never load while converting user documents.
      await py.loadPackage(['pillow', 'pytest']);
      for (const file of data.files) {
        py.FS.mkdirTree(file.path.slice(0, file.path.lastIndexOf('/')));
        py.FS.writeFile(file.path, await get(file.url));
      }
      const entry = py.pyimport('browser_entry');
      try { result = await entry.run_tests(); } finally { entry.destroy(); }
    } else if (data.kind === 'dispose') {
      inference?.dispose();
      inferenceWorker?.terminate();
      self.close();
      return;
    } else throw new Error(`Unknown request: ${data.kind}`);
    self.postMessage({ kind: 'result', id: data.id, result });
  } catch (e) {
    self.postMessage({ kind: 'error', id: data.id, error: e instanceof Error ? e.message : String(e) });
  }
}
self.onmessage = ({ data }) => { sequence = sequence.then(() => handle(data)); };
