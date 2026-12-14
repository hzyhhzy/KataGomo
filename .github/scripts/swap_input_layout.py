import io,sys
p='docs/wasm/engine-worker-b10gomoku-v2.js'
s=io.open(p,encoding='utf-8').read()
old='F32[GPU_IN+bi*SP_STRIDE+cc*225+pp]=M.HEAPF32[sp0+bi*SP_STRIDE+pp*22+cc];'
new='F32[GPU_IN+bi*SP_STRIDE+cc*225+pp]=M.HEAPF32[sp0+bi*SP_STRIDE+cc*225+pp];'
if old not in s: print('ENGINE PATTERN MISSING'); sys.exit(1)
s=s.replace(old,new,1)
io.open(p,'w',encoding='utf-8').write(s)
p2='docs/wasm/b10gpu.html'
h=io.open(p2,encoding='utf-8').read()
h=h.replace("engine-worker-b10gomoku-v2.js?v=v3t","engine-worker-b10gomoku-v2.js?v=v3w")
io.open(p2,'w',encoding='utf-8').write(h)
print('LAYOUT SWAP')
