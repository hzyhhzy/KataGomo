import io
w=io.open('docs/wasm/engine-worker-b10gomoku-v16.js',encoding='utf-8').read()
w=w.replace("const KB='gpu22'","const KB='gpu23'")
old="+' inp='+(self.__inpSum||0)"
new="+' sp='+(function(){try{return M.ccall('kg_dbg_spatial_sum','number',[],[]).toFixed(3)}catch(e){return 'err'}})()+' row='+(function(){try{return M.ccall('kg_dbg_row_sum','number',[],[]).toFixed(3)}catch(e){return 'err'}})()"
assert old in w, 'debug anchor missing'
w=w.replace(old,new,1)
io.open('docs/wasm/engine-worker-b10gomoku-v17.js','w',encoding='utf-8').write(w)
h=io.open('docs/wasm/b10gpu.html',encoding='utf-8').read()
h=h.replace('engine-worker-b10gomoku-v16.js','engine-worker-b10gomoku-v17.js')
h=h.replace('?v=v26','?v=v27')
io.open('docs/wasm/b10gpu.html','w',encoding='utf-8').write(h)
print('page v27', 'v17' in h)
