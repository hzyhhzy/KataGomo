import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v3.js').replace('gpu10','gpu11')
save('docs/wasm/engine-worker-b10gomoku-v4.js',w)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v3.js?v=v13','engine-worker-b10gomoku-v4.js?v=v14')
save('docs/wasm/b10gpu.html',h)
print('v4','gpu11' in w,'v14' in h)
