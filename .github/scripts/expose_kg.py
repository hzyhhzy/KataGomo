import io, re, sys
p='docs/wasm/b10gpu.html'
s=io.open(p,encoding='utf-8').read()
old='window.KG = {S, seek, newGame, loadSGF, toSGF, applyMove};'
new='window.KG = {S, seek, newGame, loadSGF, toSGF, applyMove, aiMove, askEngine, maybeAI, updateAll};'
if old not in s:
    print('PATTERN MISSING'); sys.exit(1)
s=s.replace(old,new,1)
s=s.replace('b10gpu.html?v=v3t','b10gpu.html?v=v3u')
io.open(p,'w',encoding='utf-8').write(s)
print('PATCHED')
