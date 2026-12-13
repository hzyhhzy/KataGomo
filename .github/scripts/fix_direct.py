import re
p='docs/wasm/gpu-worker-b10gomoku-v2.js'
s=open(p,encoding='utf-8').read()
# remove the SAB copy block added earlier
start=s.find('    if (F32 && msg.policy !== undefined) {')
if start!=-1:
    end=s.find('    }', start)
    s=s[:start]+s[end+6:]
# mark direct-port mode at start of runShared
s=s.replace("async function runShared(msg) {", "async function runShared(msg) { self.__directPort=1;", 1)
open(p,'w',encoding='utf-8').write(s)
e='docs/wasm/engine-worker-b10gomoku-v2.js'
u=open(e,encoding='utf-8').read()
u=u.replace('M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);','if(!self.__directPort){M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);}')
u=u.replace('M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);','if(!self.__directPort){M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);}')
open(e,'w',encoding='utf-8').write(u)
for f in ['docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js','docs/wasm/b10gpu.html']:
    t=open(f,encoding='utf-8').read()
    t=t.replace('gpu-worker-b10gomoku-v2.js?v=v3n','gpu-worker-b10gomoku-v2.js?v=v3p')
    t=t.replace('gpu-worker-b10-port-fix-gomoku-v2.js?v=v3n','gpu-worker-b10-port-fix-gomoku-v2.js?v=v3p')
    t=t.replace('engine-worker-b10gomoku-v2.js?v=v3n','engine-worker-b10gomoku-v2.js?v=v3p')
    open(f,'w',encoding='utf-8').write(t)
print('done')
