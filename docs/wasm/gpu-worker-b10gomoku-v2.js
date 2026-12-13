const SHADERS = {
  conv: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let oc = gid.x; let p = gid.y;
  if (oc >= pr.cout || p >= pr.p) { return; }
  let px = p % 15u; let py = p / 15u;
  var acc: f32 = 0.0;
  for (var ic:u32=0u; ic<pr.cin; ic++) {
    for (var ky:u32=0u; ky<pr.k; ky++) {
      for (var kx:u32=0u; kx<pr.k; kx++) {
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          let v = inp[ic * pr.p + u32(iy) * 15u + u32(ix)];
          let wi = oc * (pr.cin * pr.k * pr.k) + ic * (pr.k * pr.k) + ky * pr.k + kx;
          acc = acc + v * w[wi];
        }
      }
    }
  }
  if (pr.acc != 0u) { out[oc * pr.p + p] = out[oc * pr.p + p] + acc; }
  else { out[oc * pr.p + p] = acc; }
}`,
  conv1: `
struct Params { cin:u32, cout:u32, p:u32, acc:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let oc = gid.x; let p = gid.y;
  if (oc >= pr.cout || p >= pr.p) { return; }
  var acc: f32 = 0.0;
  for (var ic:u32=0u; ic<pr.cin; ic++) {
    acc = acc + inp[ic * pr.p + p] * w[oc * pr.cin + ic];
  }
  if (pr.acc != 0u) { out[oc * pr.p + p] = out[oc * pr.p + p] + acc; }
  else { out[oc * pr.p + p] = acc; }
}`,
  convT: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y;
  let lin = ty * 16u + tx;
  let oc0 = wid.x * 64u; let p0 = wid.y * 64u;
  let K = pr.cin * pr.k * pr.k;
  var acc: array<f32, 16>;
  for (var z:u32=0u; z<16u; z++) { acc[z] = 0.0; }
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    for (var t:u32=0u; t<4u; t++) {
      let ai = lin + t * 256u;
      let ar = ai / 16u; let ac = ai % 16u;
      var av: f32 = 0.0;
      if (oc0 + ar < pr.cout && k0 + ac < K) { av = w[(oc0 + ar) * K + k0 + ac]; }
      As[ai] = av;
      let bi = lin + t * 256u;
      let br = bi / 64u; let bc = bi % 64u;
      var bv: f32 = 0.0;
      let kk = k0 + br;
      if (kk < K && p0 + bc < pr.p) {
        let ic = kk / (pr.k * pr.k);
        let rem = kk % (pr.k * pr.k);
        let ky = rem / pr.k; let kx = rem % pr.k;
        let pos = p0 + bc;
        let px = pos % 15u; let py = pos / 15u;
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          bv = inp[ic * pr.p + u32(iy) * 15u + u32(ix)];
        }
      }
      Bs[bi] = bv;
    }
    workgroupBarrier();
    for (var i:u32=0u; i<4u; i++) {
      for (var j:u32=0u; j<4u; j++) {
        let arow = (tx * 4u + i) * 16u;
        let bcol = ty * 4u + j;
        var s: f32 = 0.0;
        for (var q:u32=0u; q<16u; q++) { s = s + As[arow + q] * Bs[q * 64u + bcol]; }
        acc[i * 4u + j] = acc[i * 4u + j] + s;
      }
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  for (var i:u32=0u; i<4u; i++) {
    for (var j:u32=0u; j<4u; j++) {
      let oc = oc0 + tx * 4u + i; let pos = p0 + ty * 4u + j;
      if (oc < pr.cout && pos < pr.p) {
        let id = oc * pr.p + pos;
        if (pr.acc != 0u) { out[id] = out[id] + acc[i * 4u + j]; }
        else { out[id] = acc[i * 4u + j]; }
      }
    }
  }
}`,
  convT32: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<f32, 512>;
var<workgroup> Bs: array<f32, 512>;
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y;
  let lin = ty * 8u + tx;
  let oc0 = wid.x * 32u; let p0 = wid.y * 32u;
  let K = pr.cin * pr.k * pr.k;
  var acc: array<f32, 16>;
  for (var z:u32=0u; z<16u; z++) { acc[z] = 0.0; }
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    for (var t:u32=0u; t<8u; t++) {
      let ai = lin + t * 64u;
      let ar = ai / 16u; let ac = ai % 16u;
      var av: f32 = 0.0;
      if (oc0 + ar < pr.cout && k0 + ac < K) { av = w[(oc0 + ar) * K + k0 + ac]; }
      As[ai] = av;
      let bi = lin + t * 64u;
      let br = bi / 32u; let bc = bi % 32u;
      var bv: f32 = 0.0;
      let kk = k0 + br;
      if (kk < K && p0 + bc < pr.p) {
        let ic = kk / (pr.k * pr.k);
        let rem = kk % (pr.k * pr.k);
        let ky = rem / pr.k; let kx = rem % pr.k;
        let pos = p0 + bc;
        let px = pos % 15u; let py = pos / 15u;
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          bv = inp[ic * pr.p + u32(iy) * 15u + u32(ix)];
        }
      }
      Bs[bi] = bv;
    }
    workgroupBarrier();
    for (var i:u32=0u; i<4u; i++) {
      for (var j:u32=0u; j<4u; j++) {
        let arow = (tx * 4u + i) * 16u;
        let bcol = ty * 4u + j;
        var s: f32 = 0.0;
        for (var q:u32=0u; q<16u; q++) { s = s + As[arow + q] * Bs[q * 32u + bcol]; }
        acc[i * 4u + j] = acc[i * 4u + j] + s;
      }
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  for (var i:u32=0u; i<4u; i++) {
    for (var j:u32=0u; j<4u; j++) {
      let oc = oc0 + tx * 4u + i; let pos = p0 + ty * 4u + j;
      if (oc < pr.cout && pos < pr.p) {
        let id = oc * pr.p + pos;
        if (pr.acc != 0u) { out[id] = out[id] + acc[i * 4u + j]; }
        else { out[id] = acc[i * 4u + j]; }
      }
    }
  }
}`,
  convT64x32: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 512>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y; let lin = ty * 16u + tx;
  let oc0 = wid.x * 64u; let p0 = wid.y * 32u;
  let K = pr.cin * pr.k * pr.k;
  var a00 = 0.0;
  var a01 = 0.0;
  var a10 = 0.0;
  var a11 = 0.0;
  var a20 = 0.0;
  var a21 = 0.0;
  var a30 = 0.0;
  var a31 = 0.0;
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    for (var t:u32=0u; t<4u; t++) {
      let ai = lin + t * 256u;
      let ar = ai / 16u; let ac = ai % 16u;
      var av: f32 = 0.0;
      if (oc0 + ar < pr.cout && k0 + ac < K) { av = w[(oc0 + ar) * K + k0 + ac]; }
      As[ai] = av;
    }
    for (var t:u32=0u; t<2u; t++) {
      let bi = lin + t * 256u;
      let br = bi / 32u; let bc = bi % 32u;
      var bv: f32 = 0.0;
      let kk = k0 + br;
      if (kk < K && p0 + bc < pr.p) {
        let ic = kk / (pr.k * pr.k);
        let rem = kk % (pr.k * pr.k);
        let ky = rem / pr.k; let kx = rem % pr.k;
        let pos = p0 + bc;
        let px = pos % 15u; let py = pos / 15u;
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          bv = inp[ic * pr.p + u32(iy) * 15u + u32(ix)];
        }
      }
      Bs[bi] = bv;
    }
    workgroupBarrier();
    let ar0 = (tx * 4u + 0u) * 16u;
    let ar1 = (tx * 4u + 1u) * 16u;
    let ar2 = (tx * 4u + 2u) * 16u;
    let ar3 = (tx * 4u + 3u) * 16u;
    let bc0 = ty * 2u + 0u;
    let bc1 = ty * 2u + 1u;
    for (var q:u32=0u; q<16u; q++) {
      let s0 = As[ar0 + q];
      let s1 = As[ar1 + q];
      let s2 = As[ar2 + q];
      let s3 = As[ar3 + q];
      a00 = a00 + s0 * Bs[q * 32u + bc0];
      a01 = a01 + s0 * Bs[q * 32u + bc1];
      a10 = a10 + s1 * Bs[q * 32u + bc0];
      a11 = a11 + s1 * Bs[q * 32u + bc1];
      a20 = a20 + s2 * Bs[q * 32u + bc0];
      a21 = a21 + s2 * Bs[q * 32u + bc1];
      a30 = a30 + s3 * Bs[q * 32u + bc0];
      a31 = a31 + s3 * Bs[q * 32u + bc1];
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  let oco0 = oc0 + tx * 4u + 0u;
  let oco1 = oc0 + tx * 4u + 1u;
  let oco2 = oc0 + tx * 4u + 2u;
  let oco3 = oc0 + tx * 4u + 3u;
  let ps0 = p0 + ty * 2u + 0u;
  let ps1 = p0 + ty * 2u + 1u;
  if (oco0 < pr.cout) {
    if (ps0 < pr.p) { let id = oco0 * pr.p + ps0; out[id] = select(a00, a00 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = oco0 * pr.p + ps1; out[id] = select(a01, a01 + out[id], pr.acc != 0u); }
  }
  if (oco1 < pr.cout) {
    if (ps0 < pr.p) { let id = oco1 * pr.p + ps0; out[id] = select(a10, a10 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = oco1 * pr.p + ps1; out[id] = select(a11, a11 + out[id], pr.acc != 0u); }
  }
  if (oco2 < pr.cout) {
    if (ps0 < pr.p) { let id = oco2 * pr.p + ps0; out[id] = select(a20, a20 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = oco2 * pr.p + ps1; out[id] = select(a21, a21 + out[id], pr.acc != 0u); }
  }
  if (oco3 < pr.cout) {
    if (ps0 < pr.p) { let id = oco3 * pr.p + ps0; out[id] = select(a30, a30 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = oco3 * pr.p + ps1; out[id] = select(a31, a31 + out[id], pr.acc != 0u); }
  }
}`,  normR: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let idx = c * pr.p + p;
  out[idx] = max(inp[idx] * scale[c] + bias[c], 0.0);
}`,
  actR: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= pr.c * pr.p) { return; }
  out[i] = max(inp[i], 0.0);
}`,
  norm: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> pr: Params;
fn tanhF(x:f32) -> f32 { let xc = clamp(x, -20.0, 20.0); let e = exp(2.0 * xc); return (e - 1.0) / (e + 1.0); }
fn mishF(x:f32) -> f32 {
  var sp = log(1.0 + exp(min(x, 20.0)));
  if (x > 20.0) { sp = x; }
  return x * tanhF(sp);
}
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let idx = c * pr.p + p;
  out[idx] = mishF(inp[idx] * scale[c] + bias[c]);
}`,
  act: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
fn tanhF(x:f32) -> f32 { let xc = clamp(x, -20.0, 20.0); let e = exp(2.0 * xc); return (e - 1.0) / (e + 1.0); }
fn mishF(x:f32) -> f32 {
  var sp = log(1.0 + exp(min(x, 20.0)));
  if (x > 20.0) { sp = x; }
  return x * tanhF(sp);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= pr.c * pr.p) { return; }
  out[i] = mishF(inp[i]);
}`,
  gpool: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
var<workgroup> sums: array<f32, 256>;
var<workgroup> maxs: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let c = wid.x;
  var s = 0.0; var m = -1e30;
  if (lid < 225u) { let v = inp[c * 225u + lid]; s = v; m = v; }
  sums[lid] = s; maxs[lid] = m;
  workgroupBarrier();
  var stride:u32 = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) { sums[lid] = sums[lid] + sums[lid + stride]; maxs[lid] = max(maxs[lid], maxs[lid + stride]); }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lid == 0u) {
    let mean = sums[0] / 225.0;
    out[c] = mean;
    out[pr.c + c] = mean * 0.1;
    out[pr.c * 2u + c] = maxs[0];
  }
}`,
vpool: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
var<workgroup> sums: array<f32, 256>;
var<workgroup> maxs: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
let c = wid.x;
var s = 0.0; var m = -1e30;
if (lid < 225u) { let v = inp[c * 225u + lid]; s = v; m = v; }
sums[lid] = s; maxs[lid] = m;
workgroupBarrier();
var stride:u32 = 128u;
loop {
if (stride == 0u) { break; }
if (lid < stride) { sums[lid] = sums[lid] + sums[lid + stride]; maxs[lid] = max(maxs[lid], maxs[lid + stride]); }
workgroupBarrier();
stride = stride / 2u;
}
if (lid == 0u) {
let mean = sums[0] / 225.0;
out[c] = mean;
out[pr.c + c] = mean * 0.1;
out[pr.c * 2u + c] = maxs[0];
}
}`,
  matmul: `
struct Params { ic:u32, oc:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  if (o >= pr.oc) { return; }
  var s = 0.0;
  for (var i:u32=0u; i<pr.ic; i++) { s = s + inp[i] * w[o * pr.ic + i]; }
  out[o] = s;
}`,
  addvec: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let idx = c * pr.p + p;
  out[idx] = inp[idx] + vec[c];
}`
};

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    if (f === 0) return s ? -0 : 0;
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}
function weightData(id) {
  const w = GPU.meta.weights[id];
  if (!w) throw new Error('missing weight ' + id);
  const data = new Float32Array(w.n);
  const raw = GPU.raw;
  for (let i = 0; i < w.n; i++) data[i] = f16ToF32(raw[w.off + i]);
  return data;
}
function getWeight(id) {
  if (GPU.weights.has(id)) return GPU.weights.get(id);
  const data = weightData(id);
  const buf = GPU.device.createBuffer({size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'w:' + id});
  GPU.device.queue.writeBuffer(buf, 0, data);
  GPU.gpuBytes += data.byteLength;
  GPU.weights.set(id, buf);
  return buf;
}
let PREP_SLOT = 0;
function getTensor(name, c, p, slot) {
  const ss = slot === undefined ? PREP_SLOT : slot;
  const key = ss + ':' + name;
  if (GPU.tensors.has(key)) return GPU.tensors.get(key);
  const buf = GPU.device.createBuffer({size: Math.max(4, c * p * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: 't:' + name});
  GPU.tensors.set(key, buf);
  GPU.gpuBytes += Math.max(4, c * p * 4);
  return buf;
}
function uniform(vals) {
  const buf = GPU.device.createBuffer({size: Math.max(16, Math.ceil(vals.length * 4 / 16) * 16), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
  GPU.device.queue.writeBuffer(buf, 0, new Uint32Array(vals));
  return buf;
}
function makePipeline(kind) {
  if (GPU.pipelines[kind]) return GPU.pipelines[kind];
  const module = GPU.device.createShaderModule({code: SHADERS[kind]});
  const pipeline = GPU.device.createComputePipeline({layout: 'auto', compute: {module, entryPoint: 'main'}});
  GPU.pipelines[kind] = pipeline;
  return pipeline;
}
function bindGroup(kind, entries) {
  return GPU.device.createBindGroup({layout: makePipeline(kind).getBindGroupLayout(0), entries});
}
function prepareOps(slot) {
  PREP_SLOT = slot;
  GPU.prepared[slot] = [];
  const m = GPU.meta;
  for (let oi = 0; oi < m.ops.length; oi++) {
    const op = m.ops[oi];
    if (op.op === 'conv') {
      const inp = getTensor(op.in, op.cin, op.p || P);
      const out = getTensor(op.out, op.cout, op.p || P);
      const w = getWeight(op.w);
      const ub = uniform([op.cin, op.cout, op.k, op.pad || 0, op.acc ? 1 : 0, op.p || P]);
      const bg = bindGroup('convT64x32', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:w}},
        {binding:2, resource:{buffer:out}}, {binding:3, resource:{buffer:ub}}
      ]);
      GPU.prepared[slot].push({kind:'convT64x32', bg, x:Math.ceil(op.cout/64), y:Math.ceil((op.p||P)/32)});
    } else if (op.op === 'norm') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const sc = getWeight(op.scale), bi = getWeight(op.bias);
      const ub = uniform([c, p]);
      const kind = op.relu ? 'normR' : 'norm';
      const bg = bindGroup(kind, [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:sc}},
        {binding:2, resource:{buffer:bi}}, {binding:3, resource:{buffer:out}},
        {binding:4, resource:{buffer:ub}}
      ]);
      GPU.prepared[slot].push({kind, bg, x:Math.ceil(c/16), y:Math.ceil(p/16)});
    } else if (op.op === 'act') {
      const c = op.c, p = op.p || 1;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const ub = uniform([c, p]);
      const kind = op.relu ? 'actR' : 'act';
      const bg = bindGroup(kind, [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:out}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared[slot].push({kind, bg, x:Math.ceil(c*p/64), y:1});
    } else if (op.op === 'gpool') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c*3, 1);
      const ub = uniform([c, p]);
      const bg = bindGroup('gpool', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:out}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared[slot].push({kind:'gpool', bg, x:c, y:1});
    } else if (op.op === 'vpool') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c*3, 1);
      const ub = uniform([c, p]);
      const bg = bindGroup('vpool', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:out}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared[slot].push({kind:'vpool', bg, x:c, y:1});
    } else if (op.op === 'matmul') {
      const inp = getTensor(op.in, op.ic, 1);
      const out = getTensor(op.out, op.oc, 1);
      const w = getWeight(op.w);
      const ub = uniform([op.ic, op.oc]);
      const bg = bindGroup('matmul', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:w}},
        {binding:2, resource:{buffer:out}}, {binding:3, resource:{buffer:ub}}
      ]);
      GPU.prepared[slot].push({kind:'matmul', bg, x:Math.ceil(op.oc/64), y:1});
    } else if (op.op === 'addvec') {
      const c = op.c, p = op.p || 1;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const vec = GPU.meta.weights[op.vec] ? getWeight(op.vec) : getTensor(op.vec, c, 1);
      const ub = uniform([c, p]);
      const bg = bindGroup('addvec', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:vec}},
        {binding:2, resource:{buffer:out}}, {binding:3, resource:{buffer:ub}}
      ]);
      GPU.prepared[slot].push({kind:'addvec', bg, x:Math.ceil(c/16), y:Math.ceil(p/16)});
    } else {
      throw new Error('unknown op ' + op.op);
    }
  }
}

const P = 225;
const SLOTS = 16;
const BATCH_MAX = 16;   // encode up to 4 evals into one pass/submit
const BATCH_WAIT_MS = 2;
let DUMMY_SCALE = null, DUMMY_BIAS = null;
const GPU = {
  device:null, adapter:null, meta:null, raw:null,
  weights:new Map(), tensors:new Map(), prepared:[], pipelines:{}, gpuBytes:0, staging:[]
};

async function loadModel() {
  const adapter = await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
  if (!adapter) throw new Error('no WebGPU adapter');
  if (adapter.isFallbackAdapter || /swiftshader|software/i.test(String((adapter.info&&(adapter.info.description||adapter.info.architecture))||''))) throw new Error('software WebGPU adapter; use CPU backend');
  const device = await adapter.requestDevice();
  GPU.adapter = adapter; GPU.device = device;
  const meta = await (await fetch('./dist/model.b10gomoku3.json', {cache:'no-store'})).json();
  GPU.meta = meta;
  const GH = 'https://ghfast.top/https://raw.githubusercontent.com/nana-smy/KataGomo/Gom2024/docs/wasm/dist/';
  const isLocal = /^(127\.0\.0\.1|localhost)$/.test(location.hostname);
  let res = null;
  const localUrl = './dist/model.b10gomoku3.f16.bin.gz';
  if (isLocal) {
    try { res = await fetch(localUrl, {cache:'force-cache'}); } catch (_) { res = null; }
    if (!res || !res.ok) res = null;
  }
  if (!res) {
    try { res = await fetch(GH + 'model.b10gomoku3.f16.bin.gz', {cache:'force-cache'}); } catch (_) { res = null; }
  }
  if (!res || !res.ok) res = await fetch(localUrl, {cache:'force-cache'});
  if (!res.ok) throw new Error('weights HTTP ' + res.status);
  const blob = await res.blob();
  const stream = blob.stream().pipeThrough(new DecompressionStream('gzip'));
  const buf = await new Response(stream).arrayBuffer();
  GPU.raw = new Uint16Array(buf);
  const ones = new Float32Array(128); ones.fill(1);
  DUMMY_SCALE = device.createBuffer({size:ones.byteLength, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  DUMMY_BIAS = device.createBuffer({size:ones.byteLength, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(DUMMY_SCALE, 0, ones);
  device.queue.writeBuffer(DUMMY_BIAS, 0, new Float32Array(128));
  for (const kind of ['convT64x32','norm','normR','act','actR','gpool','vpool','matmul','addvec']) {
    try {
      const mod = device.createShaderModule({code:SHADERS[kind]});
      const info = await mod.getCompilationInfo();
      if (info.messages.length) { throw new Error(kind + ' compile: ' + info.messages.map(m => m.lineNum + ':' + m.message).join(' | ')); }
      GPU.pipelines[kind] = await device.createComputePipelineAsync({layout:'auto', compute:{module:mod, entryPoint:'main'}});
    } catch (err) {
      throw new Error('shader ' + kind + ': ' + String(err && err.message || err));
    }
  }
  GPU.prepared = [];
  GPU.staging = [];
  for (let sx = 0; sx < SLOTS; sx++) {
    GPU.staging.push(device.createBuffer({size:P*4+16, usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label:'read:slot'+sx}));
    prepareOps(sx);
  }
  GPU.ready = true;
}

async function readTensor(name, c, p, slot) {
  const src = typeof name === 'string' ? getTensor(name, c, p, slot) : name;
  const bytes = Math.max(4, c * p * 4);
  const staging = GPU.device.createBuffer({size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: 'read:' + name});
  const enc = GPU.device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, staging, 0, bytes);
  GPU.device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0, bytes));
  staging.unmap();
  staging.destroy();
  return out;
}

function softmaxProb(a){let m=-Infinity;for(const x of a){if(x>m)m=x;}let sum=0;for(let i=0;i<a.length;i++){a[i]=Math.exp(a[i]-m);sum+=a[i];}for(let i=0;i<a.length;i++)a[i]/=sum;}
function probOut(pol,val){softmaxProb(pol);softmaxProb(val);}
async function runEval(spatial, global, outPolicy, outValue, slot) {
  if (slot === undefined) slot = 0;
  const inp = getTensor('spatial', 22, P, slot);
  GPU.device.queue.writeBuffer(inp, 0, spatial);
  const gn = GPU.meta.global || 39;
  const glob = getTensor('global', gn, 1, slot);
  GPU.device.queue.writeBuffer(glob, 0, global.subarray(0, gn));
  const pol = getTensor(GPU.meta.policy, 1, P, slot);
  const val = getTensor(GPU.meta.value, 3, 1, slot);
  const enc = GPU.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  for (const it of GPU.prepared[slot]) {
    pass.setPipeline(makePipeline(it.kind));
    pass.setBindGroup(0, it.bg);
    pass.dispatchWorkgroups(it.x, it.y, 1);
  }
  pass.end();
  const outBytes = P * 4 + 12;
  enc.copyBufferToBuffer(pol, 0, GPU.staging[slot], 0, P * 4);
  enc.copyBufferToBuffer(val, 0, GPU.staging[slot], P * 4, 12);
  GPU.device.queue.submit([enc.finish()]);
  await GPU.staging[slot].mapAsync(GPUMapMode.READ, 0, outBytes);
  const f32 = new Float32Array(GPU.staging[slot].getMappedRange(0, outBytes).slice(0));
  GPU.staging[slot].unmap();
  outPolicy.set(f32.subarray(0, P));
  outValue.set(f32.subarray(P, P + 3));
  probOut(outPolicy,outValue);
}

// --- batched forward: group up to BATCH_MAX independent evals into one compute pass ---
const evalQueue = [];
let evalFlushPending = false;

async function requestEval(job) { job.slot = await acquireSlot();
  return new Promise((resolve, reject) => {
    job.resolve = resolve;
    job.reject = reject;
    evalQueue.push(job);
    if (evalQueue.length >= BATCH_MAX) {
      if (evalFlushPending) { evalFlushPending = false; }
      flushEvalQueue();
    } else if (!evalFlushPending) {
      evalFlushPending = true;
      setTimeout(() => { evalFlushPending = false; flushEvalQueue(); }, BATCH_WAIT_MS);
    }
  });
}

async function flushEvalQueue() {
  if (!evalQueue.length) return;
  const jobs = evalQueue.splice(0, BATCH_MAX);
  try {
    await runEvalBatch(jobs);
    for (const j of jobs) { j.resolve(); releaseSlot(j.slot); }
  } catch (err) {
    for (const j of jobs) { j.reject(err); releaseSlot(j.slot); }
  }
  if (evalQueue.length && !evalFlushPending) {
    evalFlushPending = true;
    setTimeout(() => { evalFlushPending = false; flushEvalQueue(); }, BATCH_WAIT_MS);
  }
}

async function runEvalBatch(jobs) {
  if (!GPU.ready) throw new Error('gpu not ready');
  const n = jobs.length;
  const gn = GPU.meta.global || 39;
  for (const j of jobs) {
    const inp = getTensor('spatial', 22, P, j.slot);
    GPU.device.queue.writeBuffer(inp, 0, j.spatial);
    const glob = getTensor('global', gn, 1, j.slot);
    GPU.device.queue.writeBuffer(glob, 0, j.global.subarray(0, gn));
  }
  const ops = GPU.prepared[jobs[0].slot].length;
  const outBytes = P * 4 + 12;
  const enc = GPU.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  // Group by op index: one pipeline switch, then all batch items dispatch back-to-back.
  for (let oi = 0; oi < ops; oi++) {
    const first = GPU.prepared[jobs[0].slot][oi];
    pass.setPipeline(makePipeline(first.kind));
    for (const j of jobs) {
      const it = GPU.prepared[j.slot][oi];
      pass.setBindGroup(0, it.bg);
      pass.dispatchWorkgroups(it.x, it.y, 1);
    }
  }
  pass.end();
  for (const j of jobs) {
    const pol = getTensor(GPU.meta.policy, 1, P, j.slot);
    const val = getTensor(GPU.meta.value, 3, 1, j.slot);
    enc.copyBufferToBuffer(pol, 0, GPU.staging[j.slot], 0, P * 4);
    enc.copyBufferToBuffer(val, 0, GPU.staging[j.slot], P * 4, 12);
  }
  GPU.device.queue.submit([enc.finish()]);
  await Promise.all(jobs.map(async j => {
    await GPU.staging[j.slot].mapAsync(GPUMapMode.READ, 0, outBytes);
    const f32 = new Float32Array(GPU.staging[j.slot].getMappedRange(0, outBytes).slice(0));
    GPU.staging[j.slot].unmap();
    j.outPolicy.set(f32.subarray(0, P));
    j.outValue.set(f32.subarray(P, P + 3));
    try{if(!self.__dpol||self.__dpol<8){self.__dpol=(self.__dpol||0)+1;console.info("[dpol]",j.slot,j.outPolicy[0],j.outPolicy[1],j.outValue[0]);}}catch(e){}
    probOut(j.outPolicy,j.outValue);
  }));
  GPU.batches = (GPU.batches || 0) + 1;
  GPU.batchJobs = (GPU.batchJobs || 0) + n;
  GPU.batchMax = Math.max(GPU.batchMax || 0, n);
}

let SAB = null, CTRL = null, F32 = null;
let WASM_F32 = null;
const INPUT_OFF = 4, OUTPUT_OFF = 4 + 22*225 + 39;

let slotBusy = new Array(SLOTS).fill(false);
let slotWaiters = [];
function acquireSlot() {
  for (let i = 0; i < SLOTS; i++) if (!slotBusy[i]) { slotBusy[i] = true; return Promise.resolve(i); }
  return new Promise(res => slotWaiters.push(res));
}
function releaseSlot(i) {
  const w = slotWaiters.shift();
  if (w) w(i); else slotBusy[i] = false;
}

async function runShared(msg) {
  self.__pN=(self.__pN||0)+1; if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port eval '+self.__pN+' wasm='+(WASM_F32?1:0)+' gpu='+(GPU.ready?1:0)});
  const t0=performance.now();
  const ctrl = new Int32Array(msg.ctrlSab ? msg.ctrlSab : (WASM_F32 ? WASM_F32.buffer : msg.buffer), msg.ctrl, 1);
  try {
    if (!GPU.ready || !WASM_F32) throw new Error('gpu wasm not ready');
    const n = Math.max(1, Math.min(16, msg.batch || 1));
    const spOff = msg.spatial >> 2;
    const glOff = msg.global >> 2;
    const polOff = msg.policy >> 2;
    const valOff = msg.value >> 2;
    const GN = GPU.meta.global || 19;
    const jobs = [];
    for (let i = 0; i < n; i++) {
      const spRaw = WASM_F32.subarray(spOff + i*22*225, spOff + (i+1)*22*225);
      const spatial = new Float32Array(22*225);
      for (let p = 0; p < 225; p++) for (let c = 0; c < 22; c++) spatial[c*225+p] = spRaw[p*22+c];
      const global = WASM_F32.subarray(glOff + i*GN, glOff + (i+1)*GN);
      const outPolicy = WASM_F32.subarray(polOff + i*225, polOff + (i+1)*225);
      const outValue = WASM_F32.subarray(valOff + i*3, valOff + (i+1)*3);
      jobs.push(requestEval({spatial, global, outPolicy, outValue}));
    }
    await Promise.all(jobs);
    if (F32 && msg.policy !== undefined) {
      const po = GPU_IN + SP_STRIDE*n + GL_STRIDE*n;
      const vo = po + POL_STRIDE*n;
      for (let i=0;i<n;i++) {
        for (let k=0;k<225;k++) F32[po+i*225+k] = jobs[i].outPolicy[k];
        for (let k=0;k<3;k++) F32[vo+i*3+k] = jobs[i].outValue[k];
      }
    }
    if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out '+WASM_F32[polOff]+','+WASM_F32[valOff]});
    Atomics.or(ctrl, 0, 1 << ((msg.seq || 0) & 31));
    Atomics.notify(ctrl, 0);
    GPU.evals = (GPU.evals || 0) + 1;
    GPU.msSum = (GPU.msSum || 0) + (performance.now() - t0);
    if (GPU.evals % 32 === 0) self.postMessage({type:'gpu-debug', text:'gpu eval avg ' + (GPU.msSum / GPU.evals).toFixed(1) + 'ms over ' + GPU.evals + ' batch ' + (GPU.batchJobs/GPU.batches).toFixed(2) + ' max ' + GPU.batchMax});
  } catch (err) {
    console.error('KG eval error', err && err.message || err); self.postMessage({type:'gpu-debug',text:'eval error '+(err&&err.message||err)});
    Atomics.store(ctrl, 0, -1);
    Atomics.notify(ctrl, 0);
    throw err;
  } finally { releaseSlot(slot); }
}

if (typeof BroadcastChannel !== 'undefined') {
  const BUS = new BroadcastChannel('kgGpuEvalBus');
  BUS.onmessage = (e) => {
    if (e.data && e.data.type === 'eval') runShared(e.data).catch(()=>{});
  };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      await loadModel();
      self.postMessage({type:'ready', bytes:GPU.raw.byteLength, gpuBytes:GPU.gpuBytes});
    } else if (msg.type === 'wasm') {
      WASM_F32 = new Float32Array(msg.buffer);
      self.postMessage({type:'wasmReady', bytes:msg.buffer.byteLength});
    } else if (msg.type === 'sab') {
      SAB = msg.sab; CTRL = new Int32Array(SAB, 0, 4); F32 = new Float32Array(SAB, 0);
    } else if (msg.type === 'port') {
      self.postMessage({type:'gpu-debug',text:'port accepted '+(msg.port?1:0)});
      msg.port.onmessage = (e) => { if (e.data && e.data.type === 'eval') runShared(e.data).catch(()=>{}); };
    } else if (msg.type === 'eval') {
      if (!GPU.ready || !SAB) throw new Error('gpu not ready');
      const nb = Math.max(1, Math.min(MAXB, msg.batch || 1));
      const polOff = GPU_IN + SP_STRIDE*nb + GL_STRIDE*nb;
      const valOff = polOff + POL_STRIDE*nb;
      const jobs = [];
      for (let i = 0; i < nb; i++) {
        jobs.push({
          spatial: F32.subarray(GPU_IN + SP_STRIDE*i, GPU_IN + SP_STRIDE*(i+1)),
          global: F32.subarray(GPU_IN + SP_STRIDE*nb + GL_STRIDE*i, GPU_IN + SP_STRIDE*nb + GL_STRIDE*(i+1)),
          outPolicy: F32.subarray(polOff + POL_STRIDE*i, polOff + POL_STRIDE*(i+1)),
          outValue: F32.subarray(valOff + VAL_STRIDE*i, valOff + VAL_STRIDE*(i+1)),
          slot: i
        });
      }
      await runEvalBatch(jobs);
      GPU.directN = (GPU.directN || 0) + 1;
      GPU.directJobs = (GPU.directJobs || 0) + nb;
      if (GPU.directN === 1 || GPU.directN % 8 === 0) self.postMessage({type:'gpu-debug', text:'direct eval n=' + nb + ' calls=' + GPU.directN + ' jobs=' + GPU.directJobs});
      Atomics.store(CTRL, 2, 1);
      Atomics.notify(CTRL, 2);
    } else if (msg.type === 'batchbench') {
      const n = Math.min(8, msg.n || 4);
      const spatial = new Float32Array(22*225); for (let i=0;i<spatial.length;i++) spatial[i]=(i%7)/7;
      const global = new Float32Array(39); for (let i=0;i<global.length;i++) global[i]=(i%5)/5;
      const jobs=[]; for(let i=0;i<n;i++) jobs.push({spatial,global,outPolicy:new Float32Array(225),outValue:new Float32Array(3),slot:i});
      const t0=performance.now(); await runEvalBatch(jobs); const ms=performance.now()-t0;
      let maxd=0; for(let i=1;i<n;i++){ for(let k=0;k<225;k++) maxd=Math.max(maxd,Math.abs(jobs[i].outPolicy[k]-jobs[0].outPolicy[k])); }
      self.postMessage({type:'batchbench', n, ms, maxPolicyDiff:maxd, policy0:jobs[0].outPolicy[0], value0:jobs[0].outValue[0]});
    } else if (msg.type === 'bench') {
      const n = msg.n || 10;
      const spatial = new Float32Array(22*225); for (let i=0;i<spatial.length;i++) spatial[i]=(i%7)/7;
      const global = new Float32Array(39); for (let i=0;i<global.length;i++) global[i]=(i%5)/5;
      const pol = new Float32Array(225), val = new Float32Array(3);
      const times = [];
      for (let i=0;i<n;i++) {
        const t0=performance.now();
        await runEval(spatial, global, pol, val, 0);
        times.push(performance.now()-t0);
      }
      const warm = times.slice(3);
      const avg = warm.reduce((a,b)=>a+b,0)/Math.max(1,warm.length);
      self.postMessage({type:'bench', times, avg, policy0:pol[0], value0:val[0]});    } else if (msg.type === 'read') {
      const arr = await readTensor(msg.name, msg.c, msg.p, 0);
      self.postMessage({type:'tensor', name:msg.name, data:Array.from(arr.slice(0, 24))});
    } else if (msg.type === 'weight') {
      const d = weightData(msg.id);
      self.postMessage({type:'weight', id:msg.id, n:d.length, data:Array.from(d.slice(0, 8))});
    } else if (msg.type === 'setread') {
      const b = getTensor(msg.name, msg.c, msg.p, 0);
      GPU.device.queue.writeBuffer(b, 0, new Float32Array(msg.c*msg.p).fill(7));
      const arr = await readTensor(msg.name, msg.c, msg.p, 0);
      self.postMessage({type:'tensor', name:msg.name, data:Array.from(arr.slice(0, 8))});
    } else if (msg.type === 'rawconv') {
      const cin = msg.cin||1, cout = msg.cout||1, k = msg.k||1, p=225;      const ib = GPU.device.createBuffer({size:cin*p*4, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const wb = GPU.device.createBuffer({size:cout*cin*k*k*4, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const ob = GPU.device.createBuffer({size:cout*p*4, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
      const iv = new Float32Array(cin*p); iv.fill(1);
      const wv = new Float32Array(cout*cin*k*k); wv.fill(1);
      GPU.device.queue.writeBuffer(ib,0,iv); GPU.device.queue.writeBuffer(wb,0,wv);
      const ub = uniform([cin,cout,k,msg.pad||0,0,p]);
      const bg = bindGroup('convT64x32',[{binding:0,resource:{buffer:ib}},{binding:1,resource:{buffer:wb}},{binding:2,resource:{buffer:ob}},{binding:3,resource:{buffer:ub}}]);
      const enc=GPU.device.createCommandEncoder(); const pass=enc.beginComputePass();
      pass.setPipeline(makePipeline('convT64x32')); pass.setBindGroup(0,bg); pass.dispatchWorkgroups(Math.ceil(cout/64),Math.ceil(p/32),1); pass.end();
      const st=GPU.device.createBuffer({size:64,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      enc.copyBufferToBuffer(ob,0,st,0,64); GPU.device.queue.submit([enc.finish()]);
      await st.mapAsync(GPUMapMode.READ); const f=new Float32Array(st.getMappedRange().slice(0)); st.unmap();
      self.postMessage({type:'rawconv', data:Array.from(f)});
    }
  } catch (err) {
    self.postMessage({type:'error', error:String(err && err.stack || err)});
    if (msg.type === 'eval') { Atomics.store(CTRL, 2, -1); Atomics.notify(CTRL, 2); }
  }
};















