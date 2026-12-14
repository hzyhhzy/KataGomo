import io
h='docs/wasm/b10gpu.html'
lines=io.open(h,encoding='utf-8').read().splitlines(True)
out=[]
prev=False
for l in lines:
  is_init=l.strip()=='initWorker();'
  if is_init and prev:
    continue
  out.append(l); prev=is_init
io.open(h,'w',encoding='utf-8').write(''.join(out))
print('LINES', len(lines), len(out))
