import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
w=load('docs/wasm/engine-worker-b10gomoku-v2.js')
w=w.replace("const KB='gpu6'","const KB='gpu7'").replace('katago.js?v=gpu6','katago.js?v=gpu7')
save('docs/wasm/engine-worker-b10gomoku-v2.js',w)
print('KB7', 'gpu7' in w)
