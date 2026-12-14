import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
cfg=load('docs/wasm/dist/gtp-wasm-nn.cfg')
cfg=cfg.replace('numNNServerThreadsPerModel = 4','numNNServerThreadsPerModel = 1')
cfg=cfg.replace('numSearchThreads = 8','numSearchThreads = 8')
save('docs/wasm/dist/gtp-wasm-nn2.cfg',cfg)
h=load('docs/wasm/b10gpu.html')
h=h.replace("cfg: 'dist/gtp-wasm-nn.cfg'","cfg: 'dist/gtp-wasm-nn2.cfg'")
save('docs/wasm/b10gpu.html',h)
print('nn2', 'gtp-wasm-nn2.cfg' in h, cfg.count('numNNServerThreadsPerModel = 1'))
