import io
c='cpp/CMakeLists.txt'; t=io.open(c,encoding='utf-8').read()
if '_kg_reset' not in t:
  t=t.replace("_kg_genmove'","_kg_genmove','_kg_reset'",1)
io.open(c,'w',encoding='utf-8').write(t)
w='docs/wasm/engine-worker-b10gomoku-v2.js'; s=io.open(w,encoding='utf-8').read()
if "d.type==='reset'" not in s:
  a="if(d.type==='genmove'||d.type==='hint'){"
  n="if(d.type==='reset'){ if(ready&&M){ try{M.ccall('kg_reset','number',[],[]);postMessage({type:'reset-ok'});}catch(e){postMessage({type:'reset-err',error:String(e)});} } return; }"+ "\n    "
  s=s.replace(a,n+a,1)
io.open(w,'w',encoding='utf-8').write(s)
print('CM', '_kg_reset' in t, 'WK', "d.type==='reset'" in s)
