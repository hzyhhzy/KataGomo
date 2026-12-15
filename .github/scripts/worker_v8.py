import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v7.js').replace('gpu14','gpu15')
w=w.replace('const sp0=spatialPtr>>2;', 'const sp0=spatialPtr>>2; let __is=0; for(let __i=0;__i<22*225;__i++)__is+=Math.abs(M.HEAPF32[sp0+__i]); try{postMessage({type:"debug",text:"inp sum2="+__is.toFixed(4)+' sp0='+sp0});}catch(e){}')
save('docs/wasm/engine-worker-b10gomoku-v8.js',w)
g=load('docs/wasm/gpu-worker-b10gomoku-v2.js')
g=g.replace("if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out '", "try{self.postMessage({type:'gpu-debug',text:'sabpol '+F32[polO]});}catch(e){}"+ "if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out '")
save('docs/wasm/gpu-worker-b10gomoku-v2.js',g)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v7.js?v=v17','engine-worker-b10gomoku-v8.js?v=v18')
save('docs/wasm/b10gpu.html',h)
print('v8','gpu15' in w,'inp sum2' in w,'sabpol' in g,'v18' in h)
