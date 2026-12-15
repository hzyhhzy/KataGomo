import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
e=load('docs/wasm/engine-worker-b10gomoku-v9.js').replace("gpu16","gpu17")
save('docs/wasm/engine-worker-b10gomoku-v10.js',e)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v9.js?v=v19','engine-worker-b10gomoku-v10.js?v=v20')
save('docs/wasm/b10gpu.html',h)
print('v20' in h, 'gpu17' in e)
