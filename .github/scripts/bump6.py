import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v2.js')
w=w.replace("const KB='gpu4'","const KB='gpu6'").replace('katago.js?v=gpu4','katago.js?v=gpu6')
save('docs/wasm/engine-worker-b10gomoku-v2.js',w)
h=load('docs/wasm/b10gpu.html')
for v in ['v5b','v5c','v5','v6','v7']:
    h=h.replace('engine-worker-b10gomoku-v2.js?v='+v,'engine-worker-b10gomoku-v2.js?v=v11')
save('docs/wasm/b10gpu.html',h)
print('KB6', 'gpu6' in w, 'v11' in h)
