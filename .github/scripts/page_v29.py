import io
w=io.open('docs/wasm/engine-worker-b10gomoku-v18.js',encoding='utf-8').read()
w=w.replace("const KB='gpu24'","const KB='gpu25'")
w=w.replace("if(!self.__directPort){M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);}","M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);",1)
w=w.replace("if(!self.__directPort){M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);}","M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);",1)
assert 'self.__directPort' not in w, 'directPort still present'
io.open('docs/wasm/engine-worker-b10gomoku-v19.js','w',encoding='utf-8').write(w)
h=io.open('docs/wasm/b10gpu.html',encoding='utf-8').read()
h=h.replace('engine-worker-b10gomoku-v18.js','engine-worker-b10gomoku-v19.js')
h=h.replace('?v=v28','?v=v29')
io.open('docs/wasm/b10gpu.html','w',encoding='utf-8').write(h)
print('page v29 ok')
