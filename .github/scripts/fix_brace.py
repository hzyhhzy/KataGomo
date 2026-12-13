p='docs/wasm/gpu-worker-b10gomoku-v2.js'
s=open(p,encoding='utf-8').read()
s=s.replace('    await Promise.all(jobs);\n    }\n    if(self.__pN','    await Promise.all(jobs);\n    if(self.__pN')
open(p,'w',encoding='utf-8').write(s)
for f in ['docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js','docs/wasm/b10gpu.html']:
    t=open(f,encoding='utf-8').read()
    t=t.replace('gpu-worker-b10gomoku-v2.js?v=v3p','gpu-worker-b10gomoku-v2.js?v=v3r')
    t=t.replace('gpu-worker-b10-port-fix-gomoku-v2.js?v=v3p','gpu-worker-b10-port-fix-gomoku-v2.js?v=v3r')
    t=t.replace('engine-worker-b10gomoku-v2.js?v=v3p','engine-worker-b10gomoku-v2.js?v=v3r')
    open(f,'w',encoding='utf-8').write(t)
print('ok')
