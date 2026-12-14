import io,sys
p='docs/wasm/dist/gtp-wasm.cfg'
s=io.open(p,encoding='utf-8').read()
if 'debugSkipNeuralNet' in s:
    print('ALREADY'); sys.exit(0)
s='debugSkipNeuralNet = false\n'+s
io.open(p,'w',encoding='utf-8').write(s)
e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read()
t=t.replace("const KB='gpu1';","const KB='gpu2';")
io.open(e,'w',encoding='utf-8').write(t)
h='docs/wasm/b10gpu.html'
u=io.open(h,encoding='utf-8').read()
u=u.replace('engine-worker-b10gomoku-v2.js?v=v3y','engine-worker-b10gomoku-v2.js?v=v3z')
io.open(h,'w',encoding='utf-8').write(u)
print('NN ENABLED')
