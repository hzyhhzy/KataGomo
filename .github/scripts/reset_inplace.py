import io,sys
p='cpp/wasm_bridge.cpp'; t=io.open(p,encoding='utf-8').read()
anchor='const char* kg_last_error() { return g_lastError.c_str(); }'
fn='''
void kg_reset() {
  if(g_bot == nullptr) return;
  Board board(g_boardSize, g_boardSize);
  BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
  g_bot->setPosition(P_BLACK, board, hist);
  g_curMoves.clear();
  g_curToPlay = P_BLACK;
}
'''
if 'void kg_reset()' not in t:
  if anchor not in t: print('MISS BRIDGE'); sys.exit(1)
  t=t.replace(anchor, anchor+'\n'+fn,1); io.open(p,'w',encoding='utf-8').write(t)
p='cpp/CMakeLists.txt'; t=io.open(p,encoding='utf-8').read()
if '_kg_reset' not in t:
  t=t.replace("'_kg_genmove'","'_kg_genmove','_kg_reset'",1); io.open(p,'w',encoding='utf-8').write(t)
p='docs/wasm/engine-worker-b10gomoku-v2.js'; t=io.open(p,encoding='utf-8').read()
if "d.type==='reset'" not in t:
  anchor="if(d.type==='genmove'||d.type==='hint'){"
  add="if(d.type==='reset'){ if(ready&&M){ try{M.ccall('kg_reset','number',[],[]);postMessage({type:'reset-ok'});}catch(e){postMessage({type:'reset-err',error:String(e)});} } return; }\n    "
  if anchor not in t: print('MISS WORKER'); sys.exit(1)
  t=t.replace(anchor, add+anchor,1); io.open(p,'w',encoding='utf-8').write(t)
p='docs/wasm/b10gpu.html'; lines=io.open(p,encoding='utf-8').read().splitlines(True)
idx=None
for i,l in enumerate(lines):
  if l.strip().startswith('function newGame('): idx=i; break
if idx is None: print('MISS PAGE'); sys.exit(1)
for j in range(idx+1, min(idx+6,len(lines))):
  if lines[j].strip()=='initWorker();':
    lines[j]="    if (worker) { try { worker.postMessage({type:'reset'}); } catch (_) {} }\n"; break
io.open(p,'w',encoding='utf-8').write(''.join(lines))
print('RESET INPLACE PATCHED')
