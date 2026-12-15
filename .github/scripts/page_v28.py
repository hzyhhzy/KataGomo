import io
w=io.open('docs/wasm/engine-worker-b10gomoku-v17.js',encoding='utf-8').read()
w=w.replace("const KB='gpu23'","const KB='gpu24'")

after="    if(!self.__directPort){M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);}"
assert after in w, 'val copy anchor missing'
w=w.replace(after, after+" try{self.__gpuVal=[F32[valOff],F32[valOff+1],F32[valOff+2]];}catch(e){}",1)
old="+' row='+(function(){try{return M.ccall('kg_dbg_row_sum','number',[],[]).toFixed(3)}catch(e){return 'err'}})()"
new=old+"+' val='+((self.__gpuVal||[]).map(function(x){return (+x).toFixed(3)}).join(','))"
assert old in w, 'debug end anchor missing'
w=w.replace(old,new,1)
io.open('docs/wasm/engine-worker-b10gomoku-v18.js','w',encoding='utf-8').write(w)
h=io.open('docs/wasm/b10gpu.html',encoding='utf-8').read()
h=h.replace('engine-worker-b10gomoku-v17.js','engine-worker-b10gomoku-v18.js')
h=h.replace('?v=v27','?v=v28')
io.open('docs/wasm/b10gpu.html','w',encoding='utf-8').write(h)
print('page v28 ok')
