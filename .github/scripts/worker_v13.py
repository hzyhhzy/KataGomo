import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
g=load('docs/wasm/gpu-worker-b10gomoku-v3.js')
bad="    if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out '+F32[polOff]+','+F32[valOff+1]});"
good="  self.__pN=(self.__pN||0)+1; if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port eval '+self.__pN+' wasm='+(WASM_F32?1:0)+' gpu='+(GPU.ready?1:0)});"
if bad not in g: print('bad not found')
g=g.replace(bad,good)
save('docs/wasm/gpu-worker-b10gomoku-v4.js',g)
w=load('docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js').replace('gpu-worker-b10gomoku-v3.js?v=v3k','gpu-worker-b10gomoku-v4.js?v=v3m')
save('docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js',w)
print('ok', 'gpu-worker-b10gomoku-v4.js?v=v3m' in w)
