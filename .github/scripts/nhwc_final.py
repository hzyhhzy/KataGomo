import io,sys
e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read()
old="M.HEAPF32[sp0+bi*SP_STRIDE+cc*225+pp]"
new="M.HEAPF32[sp0+bi*SP_STRIDE+pp*22+cc]"
if old not in t: print('MISS NHWC'); sys.exit(1)
t=t.replace(old,new)
io.open(e,'w',encoding='utf-8').write(t)
h='docs/wasm/b10gpu.html'
u=io.open(h,encoding='utf-8').read().replace('engine-worker-b10gomoku-v2.js?v=v5c','engine-worker-b10gomoku-v2.js?v=v6')
io.open(h,'w',encoding='utf-8').write(u)
print('NHWC')
