import io, re

def load(p):
    with io.open(p, encoding='utf-8') as f: return f.read()

def save(p, s):
    with io.open(p, 'w', encoding='utf-8') as f: f.write(s)

c = load('cpp/CMakeLists.txt')
if '_kg_reset' not in c:
    c = c.replace("_kg_genmove'", "_kg_genmove','_kg_reset'", 1)
    save('cpp/CMakeLists.txt', c)
print('cmake', '_kg_reset' in c)

w = load('docs/wasm/engine-worker-b10gomoku-v2.js')
if "d.type==='reset'" not in w:
    a = "if(d.type==='genmove'||d.type==='hint'){"
    n = "if(d.type==='reset'){ if(ready&&M){ try{M.ccall('kg_reset','number',[],[]);postMessage({type:'reset-ok'});}catch(e){postMessage({type:'reset-err',error:String(e)});} } return; }\n    "
    w = w.replace(a, n + a, 1)
    save('docs/wasm/engine-worker-b10gomoku-v2.js', w)
print('worker', "d.type==='reset'" in w)

h = load('docs/wasm/b10gpu.html')
lines = h.splitlines(True)
idx = None
for i, l in enumerate(lines):
    if l.strip().startswith('function newGame('): idx = i; break
if idx is not None:
    for j in range(idx + 1, min(idx + 6, len(lines))):
        if lines[j].strip() == 'initWorker();':
            lines[j] = "    if (worker) { try { worker.postMessage({type:'reset'}); } catch (_) {} }\n"
h = ''.join(lines)
if "worker.postMessage({type:'reset'})" not in h:
    print('page reset missing')
else:
    save('docs/wasm/b10gpu.html', h)
print('page reset', "worker.postMessage({type:'reset'})" in h)
