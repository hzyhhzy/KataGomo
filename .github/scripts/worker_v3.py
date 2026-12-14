import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v2.js')
w=w.replace("const KB='gpu6'","const KB='gpu10'").replace('katago.js?v=gpu6','katago.js?v=gpu10')
save('docs/wasm/engine-worker-b10gomoku-v3.js',w)
h=load('docs/wasm/b10gpu.html')
h=h.replace('engine-worker-b10gomoku-v2.js?v=v12','engine-worker-b10gomoku-v3.js?v=v13')
save('docs/wasm/b10gpu.html',h)
print('v3', 'gpu10' in w, 'v13' in h)
