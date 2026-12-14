import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v4.js').replace('gpu11','gpu12')
save('docs/wasm/engine-worker-b10gomoku-v5.js',w)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v4.js?v=v14','engine-worker-b10gomoku-v5.js?v=v15')
save('docs/wasm/b10gpu.html',h)
print('v5','gpu12' in w,'v15' in h)
