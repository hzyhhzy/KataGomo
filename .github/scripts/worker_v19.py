import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
e=load('docs/wasm/engine-worker-b10gomoku-v14.js').replace('gpu20','gpu21')
e=e.replace("let s=0;for(let i=0;i<22*225;i++)s+=Math.abs(M.HEAPF32[sp0+i]);","let s=0;for(let i=0;i<22*225;i++)s+=Math.abs(M.HEAPF32[sp0+i]);self.__inpSum=s;")
e=e.replace("' info='+(self.__gpuInfo||'')});","' info='+(self.__gpuInfo||'')+' inp='+(self.__inpSum||0)});")
save('docs/wasm/engine-worker-b10gomoku-v15.js',e)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v14.js?v=v24','engine-worker-b10gomoku-v15.js?v=v25')
save('docs/wasm/b10gpu.html',h)
print('v25' in h,'inp=' in e,'__inpSum' in e)
