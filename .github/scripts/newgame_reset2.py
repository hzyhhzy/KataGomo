import io,re
h='docs/wasm/b10gpu.html'
t=io.open(h,encoding='utf-8').read()
t2=re.sub(r"(function newGame\(\) \{\s*\n\s*resetBoard\(\);)", r"\1\n    initWorker();", t, count=1)
if t2==t: print('NO CHANGE')
else: io.open(h,'w',encoding='utf-8').write(t2); print('RESET ADDED')
