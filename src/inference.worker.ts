import * as ort from 'onnxruntime-web/webgpu';
import { InferenceBackend } from './inference-backend';
import { copyTensors, type TensorWire } from './protocol';

const sessions = new Map<string, InferenceBackend<ort.InferenceSession>>();
const modelMetadata = new Map<string, Record<string, string>>();

/** Read ONNX ModelProto.metadata_props (field 14, StringStringEntryProto) without a full protobuf runtime. */
function readOnnxMetadata(bytes: Uint8Array): Record<string, string> {
  const out: Record<string, string> = {};
  const td = new TextDecoder();
  let i = 0;
  const n = bytes.length;
  const varint = () => {
    let val = 0, shift = 0;
    while (i < n) {
      const b = bytes[i++];
      val += (b & 0x7f) * (2 ** shift);
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    return val;
  };
  const skip = (wire: number) => {
    if (wire === 0) varint();
    else if (wire === 1) i += 8;
    else if (wire === 2) { const len = varint(); i += len; }
    else if (wire === 5) i += 4;
    else i = n;
  };
  while (i < n) {
    const tag = varint();
    if (tag === 0) break;
    const field = Math.floor(tag / 8), wire = tag & 7;
    if (field === 14 && wire === 2) {
      const len = varint();
      const end = Math.min(n, i + len);
      let k = '', v = '';
      while (i < end) {
        const sub = varint();
        if (sub === 0) break;
        const sf = Math.floor(sub / 8), sw = sub & 7;
        if ((sf === 1 || sf === 2) && sw === 2) {
          const slen = varint();
          if (i + slen > end) { i = end; break; }
          const s = td.decode(bytes.subarray(i, i + slen));
          i += slen;
          if (sf === 1) k = s; else v = s;
        } else skip(sw);
      }
      i = end;
      if (k) out[k] = v;
    } else skip(wire);
  }
  return out;
}

self.onmessage = async ({ data }) => {
  if (data.kind === 'init') {
    try {
      ort.env.wasm.wasmPaths = data.runtimeURL;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const forcedGpu = data.backend === 'webgpu';
      let preferGpu = false;
      if (data.backend !== 'wasm') {
        try {
          const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
          preferGpu = !!(await gpu?.requestAdapter());
        } catch { /* Adapter requests can fail even when the API is exposed. */ }
        if (!preferGpu) {
          if (forcedGpu) throw new Error('WebGPU was requested but no adapter is available');
          self.postMessage({ kind: 'progress', message: 'WebGPU adapter unavailable; using WASM' });
        }
      }
      for (const name of data.models as string[]) {
        const url = new URL(name, data.modelURL).href;
        const res = await fetch(url);
        if (!res.ok) throw new Error(`Model download (${res.status}): ${name}`);
        const bytes = await res.arrayBuffer();
        const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
          .map(n => n.toString(16).padStart(2, '0')).join('');
        if (data.sha256[name] !== hash) throw new Error(`Model checksum mismatch: ${name}`);
        const mathModel = name.startsWith('math');
        if (mathModel && !forcedGpu) self.postMessage({ kind: 'progress', message: `${name}: using CPU/WASM for math` });
        const backend = new InferenceBackend(
          gpu => ort.InferenceSession.create(bytes, {
            executionProviders: gpu ? ['webgpu', 'wasm'] : ['wasm'], enableCpuMemArena: false,
          }), preferGpu && (forcedGpu || !mathModel),
          message => self.postMessage({ kind: 'progress', message: `${name}: ${message}` }), !forcedGpu);
        await backend.load();
        sessions.set(name, backend);
        modelMetadata.set(name, readOnnxMetadata(new Uint8Array(bytes)));
      }
      const metadata = await Promise.all([...sessions].map(async ([name, s]) => {
        const session = await s.load();
        const inputMeta = Array.isArray(session.inputMetadata)
          ? session.inputMetadata.map(m => ({ name: m.name, shape: m.isTensor ? [...m.shape] : [] }))
          : session.inputNames.map(n => ({ name: n, shape: [] }));
        return {
          name,
          inputs: session.inputNames,
          outputs: session.outputNames,
          inputMeta,
          modelMeta: modelMetadata.get(name) ?? {},
        };
      }));
      self.postMessage({ kind: 'ready',
        inputs: Object.fromEntries(metadata.map(s => [s.name, s.inputs])),
        outputs: Object.fromEntries(metadata.map(s => [s.name, s.outputs])),
        inputMeta: Object.fromEntries(metadata.map(s => [s.name, s.inputMeta])),
        modelMeta: Object.fromEntries(metadata.map(s => [s.name, s.modelMeta])) });
    } catch (e) { self.postMessage({ kind: 'error', error: String(e) }); }
  } else if (data.kind === 'run') {
    try {
      const backend = sessions.get(data.model);
      if (!backend) throw new Error(`Model not loaded: ${data.model}`);
      const feed: Record<string, ort.Tensor> = {};
      const arrays = { float32: Float32Array, float64: Float64Array, int64: BigInt64Array,
        int32: Int32Array, uint8: Uint8Array, bool: Uint8Array };
      for (const [key, t] of Object.entries(data.feed) as [string, TensorWire][]) {
        const ArrayType = arrays[t.type as keyof typeof arrays];
        if (!ArrayType) throw new Error(`Unsupported tensor dtype: ${t.type}`);
        feed[key] = new ort.Tensor(t.type as ort.Tensor.Type,
          new ArrayType(t.data.buffer as ArrayBuffer, t.data.byteOffset, t.data.byteLength / ArrayType.BYTES_PER_ELEMENT), t.dims);
      }
      let result: ort.InferenceSession.ReturnType | undefined;
      try {
        result = await backend.run(session => data.outputs ? session.run(feed, data.outputs) : session.run(feed));
        const names = data.outputs ?? (await backend.load()).outputNames;
        const tensors = copyTensors(names.map((key: string) => ({ type: result![key].type,
          dims: [...result![key].dims], data: result![key].data as ArrayBufferView })), data.responseBytes);
        self.postMessage({ kind: 'result', id: data.id, tensors },
          { transfer: tensors.map(tensor => tensor.data.buffer as ArrayBuffer) });
      } finally {
        Object.values(feed).forEach(t => t.dispose());
        if (result) Object.values(result).forEach(t => t.dispose());
      }
    } catch (e) {
      self.postMessage({ kind: 'error', id: data.id, error: e instanceof Error ? e.stack : String(e) });
    }
  }
};
