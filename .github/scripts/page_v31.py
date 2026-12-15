import io
w=io.open('docs/wasm/engine-worker-b10gomoku-v20.js',encoding='utf-8').read()
w=w.replace("const KB='gpu26'","const KB='gpu27'")
old='M.HEAPF32[sp0+bi*SP_STRIDE+pp*22+cc]'
new='M.HEAPF32[sp0+bi*SP_STRIDE+cc*225+pp]'
assert old in w, 'layout anchor missing'
w=w.replace(old,new,1)
io.open('docs/wasm/engine-worker-b10gomoku-v21.js','w',encoding='utf-8').write(w)
h=io.open('docs/wasm/b10gpu.html',encoding='utf-8').read()
h=h.replace('engine-worker-b10gomoku-v20.js','engine-worker-b10gomoku-v21.js')
h=h.replace('?v=v30','?v=v31')
io.open('docs/wasm/b10gpu.html','w',encoding='utf-8').write(h)
print('page v31 nchw')
