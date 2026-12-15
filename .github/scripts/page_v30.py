import io
w=io.open('docs/wasm/engine-worker-b10gomoku-v19.js',encoding='utf-8').read()
w=w.replace("const KB='gpu25'","const KB='gpu26'")
anchor="const mpath=d.modelIsText?'/model.txt.gz':'/model.bin.gz';"
assert anchor in w, 'mpath anchor missing'
w=w.replace(anchor, "M.kgGpuEval=self.kgGpuEval; M.kgGpuEvalCalls=self.kgGpuEvalCalls; "+anchor,1)
io.open('docs/wasm/engine-worker-b10gomoku-v20.js','w',encoding='utf-8').write(w)
h=io.open('docs/wasm/b10gpu.html',encoding='utf-8').read()
h=h.replace('engine-worker-b10gomoku-v19.js','engine-worker-b10gomoku-v20.js')
h=h.replace('?v=v29','?v=v30')
io.open('docs/wasm/b10gpu.html','w',encoding='utf-8').write(h)
print('page v30 ok')
