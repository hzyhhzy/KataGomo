/* KataGomo 2026 nano ONNX worker: exposes the same eval protocol as gpu-worker.js */
const P = 225, IN = 22, GL = 39;
const INPUT_OFF = 4, OUTPUT_OFF = 4 + IN * P + GL;
let session = null, SAB = null, CTRL = null, F32 = null, WASM_F32 = null, busy = null;
let stats = { n: 0, ms: 0 };
function log(s) { self.postMessage({ type: 'gpu-debug', text: String(s) }); }

async function initModel() {
  importScripts('./dist/ort/ort.webgpu.min.js');
  const wasm = new URL('./dist/ort/ort-wasm-simd-threaded.jsep.wasm', self.location.href).href;
  const mjs = new URL('./dist/ort/ort-wasm-simd-threaded.jsep.mjs', self.location.href).href;
  ort.env.wasm.wasmPaths = { wasm, mjs };
  ort.env.wasm.numThreads = (typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated) ? 4 : 1;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = 'error';
  const url = new URL('./dist/models/freestyle15x.onnx', self.location.href).href;
  try {
    session = await ort.InferenceSession.create(url, { executionProviders: ['webgpu','wasm'], graphOptimizationLevel: 'all' });
    log('ORT session ready, threads=' + ort.env.wasm.numThreads);
  } catch (e) {
    log('ORT session failed: ' + (e && e.message || e));
  }
  self.postMessage({ type: 'ready', bytes: 5255458, gpuBytes: 0, backend: 'ONNX' });
}

function makeTensor(data, dims) { return new ort.Tensor('float32', data, dims); }

async function runEval(spatial, global, outPolicy, outValue, nb) {
  const feeds = {
    input_spatial: makeTensor(spatial, [nb, 22, 15, 15]),
    input_global: makeTensor(global, [nb, 39]),
  };
  const out = await session.run(feeds);
  const pol = out.out_policy.data;
  for (let i = 0; i < nb; i++) outPolicy.set(pol.subarray(i * 4 * 226, i * 4 * 226 + P), i * P);
  outValue.set(out.out_value.data.subarray(0, 3 * nb));
}

async function runShared(msg) {
  if (busy) await busy;
  let release;
  busy = new Promise(r => release = r);
  const t0 = performance.now();
  const ctrl = new Int32Array(WASM_F32 ? WASM_F32.buffer : msg.buffer, msg.ctrl, 1);
  try {
    if (!session || !WASM_F32) throw new Error('onnx not ready');
    const spOff = msg.spatial >> 2, glOff = msg.global >> 2;
    const polOff = msg.policy >> 2, valOff = msg.value >> 2;
    const spatial = WASM_F32.subarray(spOff, spOff + IN * P);
    const global = WASM_F32.subarray(glOff, glOff + GL);
    const outPolicy = WASM_F32.subarray(polOff, polOff + P);
    const outValue = WASM_F32.subarray(valOff, valOff + 3);
    await runEval(spatial, global, outPolicy, outValue);
    Atomics.store(ctrl, 0, 1); Atomics.notify(ctrl, 0);
    stats.n++; stats.ms += performance.now() - t0;
    if (stats.n % 32 === 0) log('onnx eval avg ' + (stats.ms / stats.n).toFixed(1) + 'ms over ' + stats.n);
  } catch (err) {
    log('eval error ' + (err && err.stack || err));
    Atomics.store(ctrl, 0, -1); Atomics.notify(ctrl, 0);
  } finally { release(); }
}

if (typeof BroadcastChannel !== 'undefined') {
  const BUS = new BroadcastChannel('kgGpuEvalBus');
  BUS.onmessage = (e) => { if (e.data && e.data.type === 'eval') runShared(e.data).catch(() => {}); };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      await initModel();
    } else if (msg.type === 'wasm') {
      WASM_F32 = new Float32Array(msg.buffer);
      self.postMessage({ type: 'wasmReady', bytes: msg.buffer.byteLength });
    } else if (msg.type === 'sab') {
      SAB = msg.sab; CTRL = new Int32Array(SAB, 0, 4); F32 = new Float32Array(SAB, 0);
    } else if (msg.type === 'eval') {
      if (!session || !SAB) throw new Error('onnx not ready');
      const nb = Math.max(1, Math.min(16, msg.batch || 1));
      const glOff = INPUT_OFF + IN * P * nb;
      const polOff = glOff + GL * nb;
      const valOff = polOff + P * nb;
      const spatial = F32.subarray(INPUT_OFF, INPUT_OFF + IN * P * nb);
      const global = F32.subarray(glOff, glOff + GL * nb);
      const outPolicy = F32.subarray(polOff, polOff + P * nb);
      const outValue = F32.subarray(valOff, valOff + 3 * nb);
      await runEval(spatial, global, outPolicy, outValue, nb);
      Atomics.store(CTRL, 2, 1); Atomics.notify(CTRL, 2);
    }
  } catch (err) {
    self.postMessage({ type: 'error', error: String(err && err.stack || err) });
    if (msg.type === 'eval') { Atomics.store(CTRL, 2, -1); Atomics.notify(CTRL, 2); }
  }
};
