import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
g=load('docs/wasm/gpu-worker-b10gomoku-v2.js').split('\n')
for i,l in enumerate(g):
    if 'port out' in l and 'postMessage' in l:
        g[i]="    if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out '+F32[polOff]+','+F32[valOff+1]});"
        print('replaced line',i+1)
save('docs/wasm/gpu-worker-b10gomoku-v2.js','\n'.join(g))
