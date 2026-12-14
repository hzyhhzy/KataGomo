import io
h='docs/wasm/b10gpu.html'
t=io.open(h,encoding='utf-8').read()
if "kind === 'move' && S.moves.length === 0" not in t:
  t=t.replace("function askEngine(kind) {","function askEngine(kind) {\n    if (kind === 'move' && S.moves.length === 0) { applyMove(7, 7, S.ai, true); S.evalLast = 0.5; return; }",1)
io.open(h,'w',encoding='utf-8').write(t)
print('PATCH2')
