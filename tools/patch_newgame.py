import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding='utf-8')

old = '''  function resetBoard() {
    S.moves = []; S.cursor = 0; S.redo = []; S.gameOver = false;
    S.thinking = false; $('thinking').classList.remove('show');
    S.last = null; S.hint = null; S.bestline = ''; S.evalLast = null;
    S.clock = {1: 0, 2: 0}; S.turnStart = Date.now(); S.turn = 1;
    S.req++;'''

new = '''  function resetBoard() {
    const wasThinking = S.thinking;
    S.moves = []; S.cursor = 0; S.redo = []; S.gameOver = false;
    S.thinking = false; $('thinking').classList.remove('show');
    S.last = null; S.hint = null; S.bestline = ''; S.evalLast = null;
    S.clock = {1: 0, 2: 0}; S.turnStart = Date.now(); S.turn = 1;
    S.req++;
    // If a search is still running, terminate its worker before starting the
    // next game. Otherwise the pending C++ genmove blocks the worker queue and
    // the next game's request never gets an answer (search hangs forever).
    if (wasThinking && worker) {
      S.ready = false;
      try { worker.terminate(); } catch (_) {}
      worker = null;
      initWorker();
    }'''

if old not in s:
    print('resetBoard pattern not found; page already patched or changed; skipping')
    print('patch_newgame skipped:', p)
    sys.exit(0)
s = s.replace(old, new, 1)
s = s.replace(
    'window.KG = {S, seek, newGame, loadSGF, toSGF, applyMove};',
    'window.KG = {S, seek, newGame, loadSGF, toSGF, applyMove, maybeAI, askEngine};',
    1,
)
p.write_text(s, encoding='utf-8')
print('patched newGame worker reset:', p)
