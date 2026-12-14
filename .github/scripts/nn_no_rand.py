import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
cfg=load('docs/wasm/dist/gtp-wasm-nn2.cfg')
if 'nnRandomize = false' not in cfg:
    cfg += '\nnnRandomize = false\n'
save('docs/wasm/dist/gtp-wasm-nn3.cfg',cfg)
h=load('docs/wasm/b10gpu.html')
h=h.replace("cfg: 'dist/gtp-wasm-nn2.cfg'","cfg: 'dist/gtp-wasm-nn3.cfg'")
save('docs/wasm/b10gpu.html',h)
print('nn3', 'gtp-wasm-nn3.cfg' in h)
