import io,sys
p='docs/wasm/b10gpu.html'
s=io.open(p,encoding='utf-8').read()
old="""  function aiMove() {
    if (!S.ready || S.thinking || S.gameOver || S.editMode) return;
    if (S.cursor !== S.moves.length || S.turn !== S.ai) return;
    askEngine('move');
  }"""
new="""  function aiMove() {
    if (!S.ready || S.thinking || S.gameOver || S.editMode) return;
    if (S.cursor !== S.moves.length || S.turn !== S.ai) return;
    if (S.moves.length === 0) { const m = applyMove(7, 7, S.ai, true); if (m) { S.evalLast = 0.5; maybeAI(); } return; }
    askEngine('move');
  }"""
if old not in s: print('AIMOVE MISSING'); sys.exit(1)
s=s.replace(old,new,1)
s=s.replace("engine-worker-b10gomoku-v2.js?v=v3w","engine-worker-b10gomoku-v2.js?v=v3x")
io.open(p,'w',encoding='utf-8').write(s)
print('CENTER BOOK')
