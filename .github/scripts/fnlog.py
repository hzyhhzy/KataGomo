import io
e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read()
t=t.replace("text:'gpuCalls='+(M.kgGpuEvalCalls||0)+' ready='+(GPUReady?1:0)+' lastN='+LAST_N","text:'gpuCalls='+(M.kgGpuEvalCalls||0)+' ready='+(GPUReady?1:0)+' fn='+(typeof self.Module.kgGpuEval)+' mfn='+(typeof M.kgGpuEval)+' n='+LAST_N")
io.open(e,'w',encoding='utf-8').write(t)
h='docs/wasm/b10gpu.html'
u=io.open(h,encoding='utf-8').read().replace('engine-worker-b10gomoku-v2.js?v=v5','engine-worker-b10gomoku-v2.js?v=v5b')
io.open(h,'w',encoding='utf-8').write(u)
print('FN')
