import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
e=load('docs/wasm/engine-worker-b10gomoku-v13.js').replace('gpu19','gpu20')
old="else if(ev.data.type==='ready'){clearTimeout(tm);res();}"
new="else if(ev.data.type==='ready'){self.__gpuInfo='bytes='+ev.data.bytes+' gpuBytes='+ev.data.gpuBytes;clearTimeout(tm);res();}"
if old not in e: print('READY NOT FOUND')
e=e.replace(old,new)
e=e.replace("' n='+LAST_N});","' n='+LAST_N+' info='+(self.__gpuInfo||'')});")
save('docs/wasm/engine-worker-b10gomoku-v14.js',e)
h=load('docs/wasm/b10gpu.html').replace('engine-worker-b10gomoku-v13.js?v=v23','engine-worker-b10gomoku-v14.js?v=v24')
save('docs/wasm/b10gpu.html',h)
print('v24' in h,'info=' in e,'gpu20' in e)
