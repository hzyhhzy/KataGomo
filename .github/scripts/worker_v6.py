import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v5.js').replace('gpu12','gpu13')
w=w.replace("if(ev.data.type==='gpu-debug'){postMessage({type:'progress',pct:95,text:ev.data.text});}", "if(ev.data.type==='gpu-debug'){postMessage({type:'progress',pct:95,text:ev.data.text});if(String(ev.data.text).indexOf('port accepted')>=0)self.__kgDirect=1;}")
w=w.replace('if(!self.__directPort){M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);}','if(!self.__kgDirect && !self.__directPort){M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);}')
w=w.replace('if(!self.__directPort){M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);}','if(!self.__kgDirect && !self.__directPort){M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);}')
save('docs/wasm/engine-worker-b10gomoku-v6.js',w)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v5.js?v=v15','engine-worker-b10gomoku-v6.js?v=v16')
save('docs/wasm/b10gpu.html',h)
print('v6', 'gpu13' in w, 'kgDirect' in w, 'v16' in h)
