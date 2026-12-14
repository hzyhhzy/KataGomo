import io,sys
p='docs/wasm/b10gpu.html'
s=io.open(p,encoding='utf-8').read()
old="    if (d.type === 'progress') { setLoad('正在装载 KataGomo', d.text, d.pct); return; }"
new="    if (d.type === 'progress') { setLoad('正在装载 KataGomo', d.text, d.pct); return; }\n    if (d.type === 'debug') { const st=$('statusText'); if (st) st.textContent = d.text; return; }"
if old not in s: print('PAGE PATTERN MISSING'); sys.exit(1)
s=s.replace(old,new,1)
s=s.replace('engine-worker-b10gomoku-v2.js?v=v3x','engine-worker-b10gomoku-v2.js?v=v3y')
io.open(p,'w',encoding='utf-8').write(s)

e='docs/wasm/engine-worker-b10gomoku-v2.js'
t=io.open(e,encoding='utf-8').read()
old2="    const sp0=spatialPtr>>2; for(let bi=0;bi<nb;bi++){for(let pp=0;pp<225;pp++){for(let cc=0;cc<22;cc++){F32[GPU_IN+bi*SP_STRIDE+cc*225+pp]=M.HEAPF32[sp0+bi*SP_STRIDE+cc*225+pp];}}}"
new2=old2+"\n    try{if(!self.__inpLog){self.__inpLog=1;let s=0;for(let i=0;i<22*225;i++)s+=Math.abs(M.HEAPF32[sp0+i]);postMessage({type:'debug',text:'inp sum='+s.toFixed(3)+' a='+M.HEAPF32[sp0]+','+M.HEAPF32[sp0+1]+' b='+M.HEAPF32[sp0+22]+','+M.HEAPF32[sp0+23]});}}catch(e){}"
if old2 not in t: print('ENGINE PATTERN MISSING'); sys.exit(1)
t=t.replace(old2,new2,1)
old3="    if(!self.__directPort){M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);} try{if(!self.__polLog"
new3="    try{if(!self.__topLog){self.__topLog=1;let bi=0,bv=-1e9;for(let i=0;i<225;i++){let v=F32[polOff+i];if(v>bv){bv=v;bi=i;}}postMessage({type:'debug',text:'pol top='+bi+' v='+bv.toFixed(4)+' p0='+F32[polOff]+' val='+F32[valOff].toFixed(4)});}}catch(e){}\n"+old3
if old3 not in t: print('TOP PATTERN MISSING'); sys.exit(1)
t=t.replace(old3,new3,1)
io.open(e,'w',encoding='utf-8').write(t)
print('DEBUG PATCH')
