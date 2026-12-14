import io,sys
src='docs/wasm/dist/gtp-wasm.cfg'
dst='docs/wasm/dist/gtp-wasm-nn.cfg'
s=io.open(src,encoding='utf-8').read()
if s.startswith('debugSkipNeuralNet'):
    pass
elif 'debugSkipNeuralNet' not in s:
    s='debugSkipNeuralNet = false\n'+s
io.open(dst,'w',encoding='utf-8').write(s)
h='docs/wasm/b10gpu.html'
u=io.open(h,encoding='utf-8').read()
u=u.replace("cfg: 'dist/gtp-wasm.cfg'","cfg: 'dist/gtp-wasm-nn.cfg'")
u=u.replace('engine-worker-b10gomoku-v2.js?v=v3z','engine-worker-b10gomoku-v2.js?v=v4a')
io.open(h,'w',encoding='utf-8').write(u)
e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read().replace("const KB='gpu2';","const KB='gpu3';")
io.open(e,'w',encoding='utf-8').write(t)
print('NEW CFG')
