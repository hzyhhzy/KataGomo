import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v2.js')
w=w.replace("const KB='gpu7'","const KB='gpu8'").replace('katago.js?v=gpu7','katago.js?v=gpu8')
save('docs/wasm/engine-worker-b10gomoku-v2.js',w)
h=load('docs/wasm/b10gpu.html')
h=h.replace('engine-worker-b10gomoku-v2.js?v=v11','engine-worker-b10gomoku-v2.js?v=v12')
save('docs/wasm/b10gpu.html',h)
print('gpu8', 'gpu8' in w, 'v12', 'v12' in h)
