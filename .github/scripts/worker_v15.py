import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
e=load('docs/wasm/engine-worker-b10gomoku-v10.js')
old="M.FS.writeFile(mpath,mb);M.FS.writeFile('/gtp.cfg',cfg);"
new=("if(!M.FS){postMessage({type:'error',error:'M.FS missing'});return;}"
     "M.FS.writeFile(mpath,mb);M.FS.writeFile('/gtp.cfg',cfg);"
     "let __mlen=-1;try{__mlen=M.FS.readFile(mpath).length;}catch(e){}"
     "if(__mlen!==mb.length){postMessage({type:'error',error:'modelLen mismatch '+__mlen+' vs '+mb.length});return;}")
if old not in e: print('OLD NOT FOUND')
e=e.replace(old,new)
save('docs/wasm/engine-worker-b10gomoku-v11.js',e)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v10.js?v=v20','engine-worker-b10gomoku-v11.js?v=v21')
save('docs/wasm/b10gpu.html',h)
print('v21' in h, '__mlen' in e)
