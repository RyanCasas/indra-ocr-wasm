export interface IndraOptions {
  /** Directory produced by npm run assets (default: /runtime/). */
  runtimeURL?: string | URL;
  /** Use the full Pyodide and ONNX binaries from startup. */
  fullRuntime?: boolean;
  /** Model set. Tiny supports printed Latin text, layout and tables. */
  variant?: 'default' | 'tiny';
  /** Directory containing this variant's manifest.json (default: /models/ or /models/tiny/). */
  modelURL?: string | URL;
  /** auto: prefer WebGPU, keep math on CPU, and recover on WASM.
   * webgpu: request WebGPU for all models including math; fail if unavailable.
   * wasm: force CPU. Unsupported GPU operators can still use WASM. Default: auto. */
  backend?: 'auto' | 'webgpu' | 'wasm';
  mode?: 'auto' | 'ocr' | 'text';
  dpi?: number;
  /** @deprecated Upstream 1.1 always determines reading order from layout; this option is ignored. */
  pdfOrder?: boolean;
  imageOcr?: boolean;
  furniture?: boolean;
  /** Enable math recognition on the default variant (default: false). */
  math?: boolean;
  /** Include per-word bounding boxes on each line (default: false). */
  words?: boolean;
  /** Maximum total tensor bytes per ONNX response (default: 64 MiB). */
  responseBytes?: number;
  inferenceTimeoutMs?: number;
  onProgress?: (message: string) => void;
  onLog?: (message: string, stream: 'stdout' | 'stderr') => void;
}
export interface ConvertOptions { maxPages?: number; password?: string; rotation?: number | Record<number, number> }
export interface Word { box: number[]; text: string }
export interface Line { box: number[]; text: string; conf: number; words?: Word[] | null }
export interface Block { label: string; bbox: number[]; text: string }
export interface Page {
  page: number;
  text: string;
  markdown: string | null;
  lines: Line[];
  blocks: Block[];
  source: 'ocr' | 'text' | 'hybrid' | 'error';
  note: string;
  rotation: number;
  skew: number;
  /** True for pages set in vertical columns; boxes remain in the input frame. */
  vertical: boolean;
  timings: Record<string, number>;
}
export type Input = Blob | ArrayBuffer | Uint8Array;
const wasmFailure = /unreachable|WebAssembly\.|RuntimeError|memory access out of bounds|indirect call|function signature mismatch|Aborted\(|ONNX inference timed out/i;
type Pending = { resolve: (result: any) => void; reject: (reason: Error) => void };

export class Indra {
  private worker!: Worker;
  private full: boolean;
  private crashed?: Error;
  private sequence = Promise.resolve();
  private initOptions!: object;
  private pending = new Map<number, Pending>();
  private nextId = 1;
  private disposed = false;
  readonly versions: { upstream: string; models: string };

  private constructor(private options: IndraOptions) {
    this.full = options.fullRuntime ?? false;
    this.versions = { upstream: '', models: '' };
    this.start();
  }

  private start() {
    const options = this.options;
    const worker = this.worker = new Worker(new URL('./runtime.worker.js', import.meta.url), { type: 'module' });
    this.crashed = undefined;
    worker.onmessage = ({ data }) => {
      if (worker !== this.worker || this.disposed) return;
      if (data.kind === 'fatal') { crash(new Error(data.error)); return; }
      if (data.kind === 'progress') { options.onProgress?.(data.message); return; }
      if (data.kind === 'stdout' || data.kind === 'stderr') { options.onLog?.(data.message, data.kind); return; }
      const request = this.pending.get(data.id);
      if (!request) return;
      this.pending.delete(data.id);
      if (data.kind === 'error') request.reject(new Error(data.error));
      else request.resolve(data.result);
    };
    const crash = (error: Error) => {
      if (worker !== this.worker || this.disposed) return;
      this.crashed = error;
      this.fail(error);
    };
    worker.onerror = e => {
      if (!this.full) e.preventDefault();
      crash(new Error(e.message || 'Indra worker failed'));
    };
    worker.onmessageerror = () => crash(new Error('Indra worker message could not be decoded'));
  }

  private async initialize() {
    Object.assign(this.versions, await this.request('init', {
      options: { ...this.initOptions, fullRuntime: this.full },
    }));
  }

  private async recover() {
    if (this.disposed) throw new Error('Indra has been disposed');
    this.full = true;
    this.worker.terminate();
    this.start();
    this.options.onProgress?.('Retrying with full WebAssembly runtimes');
    try { await this.initialize(); }
    catch (error) { this.dispose(); throw error; }
  }

  static async create(options: IndraOptions = {}): Promise<Indra> {
    const { variant = 'default' } = options;
    if (variant !== 'default' && variant !== 'tiny') throw new TypeError('Invalid variant');
    if (variant === 'tiny' && options.math) throw new TypeError('The tiny variant does not support math');
    if (options.backend !== undefined && !['auto', 'webgpu', 'wasm'].includes(options.backend)) throw new TypeError('Invalid backend');
    if (options.mode !== undefined && !['auto', 'ocr', 'text'].includes(options.mode)) throw new TypeError('Invalid mode');
    if (options.dpi !== undefined && (!Number.isFinite(options.dpi) || options.dpi <= 0)) throw new TypeError('dpi must be positive');
    if (options.responseBytes !== undefined && (!Number.isSafeInteger(options.responseBytes) || options.responseBytes < 1024)) throw new TypeError('responseBytes must be an integer >= 1024');
    if (options.inferenceTimeoutMs !== undefined && (!Number.isFinite(options.inferenceTimeoutMs) || options.inferenceTimeoutMs <= 0)) throw new TypeError('inferenceTimeoutMs must be positive');
    const { onProgress, onLog, runtimeURL, modelURL, ...config } = options;
    const directory = (url: string | URL) => {
      const resolved = new URL(url, globalThis.location.href);
      if (!resolved.pathname.endsWith('/')) resolved.pathname += '/';
      return resolved.href;
    };
    const client = new Indra(options);
    try {
      client.initOptions = { ...config, variant,
        runtimeURL: directory(runtimeURL ?? '/runtime/'),
        modelURL: directory(modelURL ?? (variant === 'tiny' ? '/models/tiny/' : '/models/')) };
      try { await client.initialize(); }
      catch (error) {
        if (client.full) throw error;
        await client.recover();
      }
      return client;
    } catch (e) { client.dispose(); throw e; }
  }

  /** Input bytes stay in this browser. Invalid files reject; per-page errors
   * are returned with source="error", exactly as Indra's Converter does. */
  async convert(input: Input, options: ConvertOptions = {}): Promise<Page[]> {
    if (this.disposed) throw new Error('Indra has been disposed');
    if (options.maxPages !== undefined && (!Number.isSafeInteger(options.maxPages) || options.maxPages < 0)) throw new TypeError('maxPages must be a nonnegative integer');
    if (options.password !== undefined && typeof options.password !== 'string') throw new TypeError('password must be a string');
    // Always copy buffers, so callers retain ownership (including sliced views).
    const bytes = input instanceof Blob ? await input.arrayBuffer()
      : input instanceof Uint8Array ? input.slice().buffer : input.slice(0);
    const data = { bytes, options: {
      max_pages: options.maxPages ?? 0, password: options.password ?? null,
      ...(options.rotation !== undefined ? { rotation: options.rotation } : {}),
    } };
    // Keep an owned copy until the operation completes. A trap invalidates the
    // worker, so restart once and replay before sending the next document.
    const run = this.sequence.then(async () => {
      try {
        const pages: Page[] = await this.request('convert', data);
        if (this.full || !pages.some(page => page.source === 'error' && wasmFailure.test(page.note))) return pages;
      } catch (error) {
        if (this.full || this.disposed || (!this.crashed && !wasmFailure.test(String(error)))) throw error;
      }
      await this.recover();
      return this.request('convert', data);
    });
    this.sequence = run.then(() => {}, () => {});
    return run;
  }

  /** Files and pages retain input order. One instance serializes conversions. */
  async convertMany(inputs: Iterable<Input>, options: ConvertOptions = {}) {
    const results: ({ pages: Page[] } | { error: Error })[] = [];
    for (const input of inputs) {
      try { results.push({ pages: await this.convert(input, options) }); }
      catch (e) { results.push({ error: e instanceof Error ? e : new Error(String(e)) }); }
    }
    return results;
  }

  /** @internal Runs unmodified upstream tests inside the production WASM worker. */
  runTests(files: { path: string; url: string }[]): Promise<number> {
    return this.request('test', { files });
  }

  /** Terminates the runtime and its nested inference worker, cancels pending work. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.worker.postMessage({ kind: 'dispose' });
    this.worker.terminate();
    this.fail(new Error('Indra has been disposed'));
  }
  private fail(error: Error) {
    for (const request of this.pending.values()) request.reject(error);
    this.pending.clear();
  }
  private request(kind: string, data: object): Promise<any> {
    if (this.disposed) return Promise.reject(new Error('Indra has been disposed'));
    if (this.crashed) return Promise.reject(this.crashed);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try { this.worker.postMessage({ id, kind, ...data }); }
      catch (e) { this.pending.delete(id); reject(e); }
    });
  }
}
export const createIndra = (options?: IndraOptions) => Indra.create(options);
