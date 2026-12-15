import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
e=load('docs/wasm/engine-worker-b10gomoku-v12.js').replace('gpu18','gpu19')
save('docs/wasm/engine-worker-b10gomoku-v13.js',e)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v12.js?v=v22','engine-worker-b10gomoku-v13.js?v=v23')
save('docs/wasm/b10gpu.html',h)
print('v23' in h,'gpu19' in e)
