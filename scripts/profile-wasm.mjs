import { BinaryReader, BinaryReaderState as State, OperatorCode } from 'wasmparser';
import { instrumentWasmInProcess } from 'wasmshake';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { shakeRuntime } from './shake-runtime.mjs';
import { basename } from 'node:path';
import { createHash } from 'node:crypto';

const workers = {
  '/dist/runtime.worker.js': '/runtime/pyodide/pyodide.asm.wasm',
  '/dist/inference.worker.js': '/runtime/ort/ort-wasm-simd-threaded.asyncify.wasm',
};
const paths = Object.values(workers);
function readOriginal(path) {
  return readFile('public' + path.replace('/runtime/', '/runtime/full/'));
}
const dir = 'test-results/wasmshake';
const marker = 'wasmshake:';

function observeGpu() {
  if (self.GPUComputePassEncoder) {
    const proto = GPUComputePassEncoder.prototype;
    const dispatch = proto.dispatchWorkgroups;
    proto.dispatchWorkgroups = function (...args) {
      const result = dispatch.apply(this, args);
      console.log('WebGPU dispatch');
      proto.dispatchWorkgroups = dispatch;
      return result;
    };
  }
}

// Flush new hits before a response can cause the parent to terminate the worker.
function install(marker, path) {
  let api;
  for (const key of ['instantiate', 'instantiateStreaming']) {
    const original = WebAssembly[key];
    WebAssembly[key] = async (...args) => {
      const result = await original(...args);
      const exports = (result.instance ?? result).exports;
      if (exports.__wasmshake_num_funcs) api = exports;
      return result;
    };
  }
  const send = self.postMessage.bind(self);
  const seen = [];
  self.postMessage = (...args) => {
    if (api) {
      const count = api.__wasmshake_num_funcs();
      const hits = [];
      for (let i = 0; i < count / 64; i++) {
        const mask = api.__wasmshake_get_mask(i);
        if (mask === seen[i]) continue;
        const delta = mask & ~(seen[i] ?? 0n);
        seen[i] = mask;
        for (let j = 0; j < 64; j++) if (delta & (1n << BigInt(j))) hits.push(i * 64 + j);
      }
      if (hits.length) console.log(marker + JSON.stringify([path, count, hits]));
    }
    send(...args);
  };
}

export async function profiler(backend) {
  const modules = new Map();
  for (const path of paths) {
    const input = await readOriginal(path);
    const { bytes, report } = instrumentWasmInProcess(input);
    console.log(path, report.numFuncs);
    modules.set(path, { input, bytes, hits: new Set(), count: report.numFuncs });
  }
  return {
    transform(path, data) {
      if (modules.has(path)) return modules.get(path).bytes;
      if (workers[path]) {
        return Buffer.from(`(${observeGpu})();(${install})('${marker}', '${workers[path]}');\n${data}`);
      }
      return data;
    },
    collect(message) {
      if (!message.text().startsWith(marker)) return;
      const [path, count, hits] = JSON.parse(message.text().slice(marker.length));
      const mod = modules.get(path);
      assert.equal(count, mod.count);
      for (const hit of hits) mod.hits.add(hit);
    },
    async save() {
      await mkdir(dir + '/' + backend, { recursive: true });
      for (const [path, { input, hits, count }] of modules) {
        if (!hits.size) throw new Error('Empty trace for ' + path);
        const profile = { definedFuncs: count, executed_funcs: [...hits].sort((a, b) => a - b) };
        console.log(path, hits.size, count);
        await writeFile(
          dir + '/' + backend + '/' + basename(path) + '.json',
          JSON.stringify({ sha256: createHash('sha256').update(input).digest('hex'), profile }),
        );
      }
    },
  };
}

export async function candidates() {
  const modules = new Map();
  const profiles = {};
  for (const path of paths) {
    const input = await readOriginal(path);
    const name = basename(path);
    const hits = new Set();
    const sha256 = createHash('sha256').update(input).digest('hex');
    let definedFuncs;
    for (const backend of ['wasm', 'auto', 'webgpu']) {
      const trace = JSON.parse(await readFile(`${dir}/${backend}/${name}.json`));
      assert.equal(trace.sha256, sha256, 'Stale trace for ' + name);
      definedFuncs ??= trace.profile.definedFuncs;
      assert.ok(trace.profile.executed_funcs.length > 0);
      assert.equal(trace.profile.definedFuncs, definedFuncs);
      for (const hit of trace.profile.executed_funcs) hits.add(hit);
    }
    if (name === 'pyodide.asm.wasm') includePythonCallees(input, hits, definedFuncs);
    profiles[name] = { sha256, profile: { definedFuncs, executed_funcs: [...hits].sort((a, b) => a - b) } };
    modules.set(path, shakeRuntime(name, input, profiles[name]));
  }
  return {
    transform(path, data) {
      if (path === '/dist/inference.worker.js') return Buffer.from(`(${observeGpu})();\n${data}`);
      return modules.get(path) ?? data;
    },
    async save() {
      await writeFile(dir + '/profiles.json', JSON.stringify(profiles) + '\n');
    },
  };
}

// Pyodide can call finalizers after the last worker response. Python's hash
// seed also changes which branches run. Preserve direct calls transitively
// from traced functions and every void(pointer) callback.
function includePythonCallees(input, hits, count) {
  const imports = WebAssembly.Module.imports(new WebAssembly.Module(input)).filter(
    (i) => i.kind === 'function',
  ).length;
  const reader = new BinaryReader();
  reader.setData(input.buffer, input.byteOffset, input.byteOffset + input.length, true);
  const callbacks = [];
  const calls = [];
  let body = -1;
  while (reader.read()) {
    const value = reader.result;
    switch (reader.state) {
      case State.ERROR:
        throw reader.error;
      case State.TYPE_SECTION_ENTRY:
        callbacks.push(
          value.params?.length === 1 && value.params[0].code === -1 && value.returns.length === 0,
        );
        break;
      case State.FUNCTION_SECTION_ENTRY:
        if (callbacks[value.typeIndex]) hits.add(calls.length);
        calls.push([]);
        break;
      case State.BEGIN_FUNCTION_BODY:
        body++;
        break;
      case State.CODE_OPERATOR:
        if (
          (value.code === OperatorCode.call || value.code === OperatorCode.return_call) &&
          value.funcIndex >= imports
        )
          calls[body].push(value.funcIndex - imports);
        break;
    }
  }
  assert.equal(body + 1, count);
  for (const id of hits) for (const callee of calls[id]) hits.add(callee);
}
