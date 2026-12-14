import io,sys
p='docs/wasm/b10gpu.html'
s=io.open(p,encoding='utf-8').read()
old="    if (d.type === 'debug') { const st=$('statusText'); if (st) st.textContent = d.text; return; }"
new="    if (d.type === 'debug') { try { localStorage.setItem('kgDebug', d.text); } catch (_) {} const st=$('statusText'); if (st) st.textContent = d.text; return; }"
if old not in s: print('MISS'); sys.exit(1)
s=s.replace(old,new,1).replace('engine-worker-b10gomoku-v2.js?v=v4a','engine-worker-b10gomoku-v2.js?v=v4b')
io.open(p,'w',encoding='utf-8').write(s)
print('DEBUG STORE')
