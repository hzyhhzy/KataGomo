import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
e=load('docs/wasm/engine-worker-b10gomoku-v11.js').replace('gpu17','gpu18')
save('docs/wasm/engine-worker-b10gomoku-v12.js',e)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v11.js?v=v21','engine-worker-b10gomoku-v12.js?v=v22')
save('docs/wasm/b10gpu.html',h)
print('v22' in h,'gpu18' in e)
