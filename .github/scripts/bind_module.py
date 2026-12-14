import io,sys
e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read()
old="M.kgGpuEval=self.kgGpuEval; /* removed kg_set_gpu_enabled */"
new="self.Module=M; self.Module.kgGpuEval=self.kgGpuEval; M.kgGpuEval=self.kgGpuEval;\n    try{postMessage({type:'debug',text:'modFn='+(typeof self.Module.kgGpuEval)+' mFn='+(typeof M.kgGpuEval)});}catch(e){}"
if old not in t: print('MISS m'); sys.exit(1)
t=t.replace(old,new,1)
io.open(e,'w',encoding='utf-8').write(t)
h='docs/wasm/b10gpu.html'
u=io.open(h,encoding='utf-8').read().replace('engine-worker-b10gomoku-v2.js?v=v4c','engine-worker-b10gomoku-v2.js?v=v4d')
io.open(h,'w',encoding='utf-8').write(u)
print('MODULE BIND')
