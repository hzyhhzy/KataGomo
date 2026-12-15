import io, shutil
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
shutil.copyfile('docs/wasm/gpu-worker-b10gomoku-v2.js','docs/wasm/gpu-worker-b10gomoku-v3.js')
w=load('docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js')
w=w.replace("gpu-worker-b10gomoku-v2.js?v=v3t","gpu-worker-b10gomoku-v3.js?v=v3k")
w=w.replace("gpu-worker-b10gomoku-v2.js?v=v3n","gpu-worker-b10gomoku-v3.js?v=v3k")
save('docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js',w)
print('v3k' in w)
