import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
g=load('docs/wasm/gpu-worker-b10gomoku-v2.js')
g=g.replace('const spOff = msg.spatial >> 2;','const spOff = GPU_IN;')
g=g.replace('const glOff = msg.global >> 2;','const glOff = GPU_IN + 22*225*n;')
g=g.replace('const polOff = msg.policy >> 2;','const polOff = GPU_IN + 22*225*n + 39*n;')
g=g.replace('const valOff = msg.value >> 2;','const polOff2 = GPU_IN + 22*225*n + 39*n; const valOff = polOff2 + 225*n;')
g=g.replace('WASM_F32.subarray(spOff','F32.subarray(spOff').replace('WASM_F32.subarray(glOff','F32.subarray(glOff').replace('WASM_F32.subarray(polOff','F32.subarray(polOff').replace('WASM_F32.subarray(valOff','F32.subarray(valOff')
save('docs/wasm/gpu-worker-b10gomoku-v2.js',g)
w=load('docs/wasm/engine-worker-b10gomoku-v7.js').replace('gpu14','gpu16')
save('docs/wasm/engine-worker-b10gomoku-v9.js',w)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v7.js?v=v17','engine-worker-b10gomoku-v9.js?v=v19')
save('docs/wasm/b10gpu.html',h)
print('gpu16','gpu16' in w,'v19' in h,'F32sub','F32.subarray(spOff' in g)
