import io,sys
e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read()
old="      const raw=M.ccall('kg_genmove','string',['string','number','number','number'],[d.moves||'',d.color||2,Number(d.seconds)||3,apply]);"
new=old+"\n      try{postMessage({type:'debug',text:'gpuCalls='+(M.kgGpuEvalCalls||0)+' ready='+(GPUReady?1:0)+' lastN='+LAST_N});}catch(e){}"
if old not in t: print('MISS'); sys.exit(1)
t=t.replace(old,new,1)
io.open(e,'w',encoding='utf-8').write(t)
h='docs/wasm/b10gpu.html'
u=io.open(h,encoding='utf-8').read().replace('engine-worker-b10gomoku-v2.js?v=v4b','engine-worker-b10gomoku-v2.js?v=v4c')
io.open(h,'w',encoding='utf-8').write(u)
print('CALL LOG')
