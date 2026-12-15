import io
w=io.open('docs/wasm/engine-worker-b10gomoku-v20.js',encoding='utf-8').read()
w=w.replace("const KB='gpu26'","const KB='gpu28'")
io.open('docs/wasm/engine-worker-b10gomoku-v22.js','w',encoding='utf-8').write(w)
h=io.open('docs/wasm/b10gpu.html',encoding='utf-8').read()
h=h.replace('engine-worker-b10gomoku-v20.js','engine-worker-b10gomoku-v22.js')
h=h.replace('?v=v30','?v=v32')
io.open('docs/wasm/b10gpu.html','w',encoding='utf-8').write(h)
print('page v32')
