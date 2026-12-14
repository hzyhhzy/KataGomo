import io,sys
p='docs/wasm/b10gpu.html'
s=io.open(p,encoding='utf-8').read()
old="  S.ready = true; S.backend = d.backend || 'EIGEN';"
new="  S.ready = true; S.backend = d.backend || 'EIGEN';\n  if (location.search.indexOf('auto=1') >= 0) setTimeout(autoSelfplay, 300);"
if old not in s: print('READY MISSING'); sys.exit(1)
s=s.replace(old,new,1)
old2="  // expose minimal debug surface"
new2="""  function autoSelfplay() {
    const q = new URLSearchParams(location.search);
    const target = parseInt(q.get('games') || '20', 10);
    S.seconds = parseFloat(q.get('secs') || '1');
    const rec = {games:0, black:0, white:0, draw:0, run:true, moves:[], started:Date.now()};
    window.__auto = rec;
    function step() {
      if (!rec.run) return;
      if (S.gameOver) {
        rec.games++;
        const last = S.moves[S.moves.length - 1];
        const w = last ? winAt(last.x, last.y, last.c) : {five:false};
        if (w.five) rec[last.c === 1 ? 'black' : 'white']++;
        else rec.draw++;
        rec.moves.push({winner: w.five ? last.c : 0, n: S.moves.length, v: last ? (last.visits || 0) : 0});
        localStorage.setItem('kg-auto', JSON.stringify(rec));
        document.body.dataset.auto = JSON.stringify(rec);
        if (rec.games >= target) { rec.run = false; setStatus('AUTO DONE'); return; }
        newGame(); S.ai = 1; setTimeout(step, 300); return;
      }
      if (!S.thinking && S.cursor === S.moves.length) { S.ai = S.turn; askEngine('move'); }
      setTimeout(step, 250);
    }
    newGame(); S.ai = 1; setTimeout(step, 200);
  }

  // expose minimal debug surface"""
if old2 not in s: print('EXPOSE MISSING'); sys.exit(1)
s=s.replace(old2,new2,1)
io.open(p,'w',encoding='utf-8').write(s)
print('AUTO PATCHED')
