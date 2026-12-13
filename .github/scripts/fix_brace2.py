import re
p='docs/wasm/gpu-worker-b10gomoku-v2.js'
s=open(p,encoding='utf-8').read()
s2=re.sub(r'(await Promise\.all\(jobs\);)\s*\}\s*\n\s*(if\(self\.__pN)', r'\1\n    \2', s, count=1)
print('changed', s2!=s)
open(p,'w',encoding='utf-8').write(s2)
for f in ['docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js','docs/wasm/b10gpu.html']:
    t=open(f,encoding='utf-8').read()
    t=t.replace('gpu-worker-b10gomoku-v2.js?v=v3r','gpu-worker-b10gomoku-v2.js?v=v3s')
    t=t.replace('gpu-worker-b10-port-fix-gomoku-v2.js?v=v3r','gpu-worker-b10-port-fix-gomoku-v2.js?v=v3s')
    t=t.replace('engine-worker-b10gomoku-v2.js?v=v3r','engine-worker-b10gomoku-v2.js?v=v3s')
    open(f,'w',encoding='utf-8').write(t)
