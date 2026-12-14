import io
h='docs/wasm/b10gpu.html'
lines=io.open(h,encoding='utf-8').read().splitlines(True)
idx=None
for i,l in enumerate(lines):
  if l.strip().startswith('function newGame('):
    idx=i; break
if idx is None:
  print('NO NG')
else:
  inserted=False
  for j in range(idx+1, min(idx+5,len(lines))):
    if 'resetBoard();' in lines[j] and 'initWorker' not in lines[j]:
      lines.insert(j+1,'    initWorker();\n'); inserted=True; break
  if inserted:
    io.open(h,'w',encoding='utf-8').write(''.join(lines)); print('INSERTED')
  else: print('NO RESET LINE')
