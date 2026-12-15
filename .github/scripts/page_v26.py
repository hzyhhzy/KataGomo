import io
w=io.open('docs/wasm/engine-worker-b10gomoku-v15.js',encoding='utf-8').read()
w=w.replace("const KB='gpu21'","const KB='gpu22'")
io.open('docs/wasm/engine-worker-b10gomoku-v16.js','w',encoding='utf-8').write(w)
h=io.open('docs/wasm/b10gpu.html',encoding='utf-8').read()
h=h.replace('engine-worker-b10gomoku-v15.js','engine-worker-b10gomoku-v16.js')
h=h.replace('?v=v25','?v=v26')
io.open('docs/wasm/b10gpu.html','w',encoding='utf-8').write(h)
print('page patched', 'v16' in h, 'v26' in h)
