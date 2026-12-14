import io,sys
h='docs/wasm/b10gpu.html'
t=io.open(h,encoding='utf-8').read()
old="  function askEngine(kind) {\n    if (!S.ready || S.thinking || S.gameOver || !worker) return;"
new="  function askEngine(kind) {\n    if (!S.ready || S.thinking || S.gameOver || !worker) return;\n    if (kind === 'move' && S.moves.length === 0) { applyMove(7, 7, S.ai, true); S.evalLast = 0.5; return; }"
if old not in t: print('MISS ASK'); sys.exit(1)
t=t.replace(old,new,1)
io.open(h,'w',encoding='utf-8').write(t)
print('CENTER ASK')
