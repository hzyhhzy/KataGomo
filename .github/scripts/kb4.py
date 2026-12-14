import io
e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read().replace("const KB='gpu3'","const KB='gpu4'").replace("dist/gpu/katago.js?v=gpu1","dist/gpu/katago.js?v=gpu4")
io.open(e,'w',encoding='utf-8').write(t)
h='docs/wasm/b10gpu.html'
u=io.open(h,encoding='utf-8').read().replace('engine-worker-b10gomoku-v2.js?v=v4d','engine-worker-b10gomoku-v2.js?v=v5')
io.open(h,'w',encoding='utf-8').write(u)
print('KB4')
