import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v6.js').replace('gpu13','gpu14')
w=w.replace(";if(String(ev.data.text).indexOf('port accepted')>=0)self.__kgDirect=1;",';')
w=w.replace('if(!self.__kgDirect && !self.__directPort)','if(!self.__directPort)')
save('docs/wasm/engine-worker-b10gomoku-v7.js',w)
g=load('docs/wasm/gpu-worker-b10gomoku-v2.js')
copy='const polO=4+22*225*n+39*n, valO=polO+225*n; for (let i=0;i<n;i++){ const ps=(msg.policy>>2)+i*225; const vs=(msg.value>>2)+i*3; F32.set(WASM_F32.subarray(ps,ps+225),polO+i*225); F32.set(WASM_F32.subarray(vs,vs+3),valO+i*3); } '
if 'const polO=4+22*225*n' not in g:
    g=g.replace("if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out '", copy+"if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out ",1)
    save('docs/wasm/gpu-worker-b10gomoku-v2.js',g)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v6.js?v=v16','engine-worker-b10gomoku-v7.js?v=v17')
save('docs/wasm/b10gpu.html',h)
print('v7','gpu14' in w,'polO' in g,'v17' in h)
