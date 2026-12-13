import sys
p='docs/wasm/b10gpu.html'
s=open(p,encoding='utf-8').read()
s=s.replace('engine-worker-b10gomoku-v2.js?v=v3e','engine-worker-b10gomoku-v2.js?v=v3n')
s=s.replace('gpu-worker-b10gomoku-v2.js?v=v3e','gpu-worker-b10gomoku-v2.js?v=v3n')
open(p,'w',encoding='utf-8').write(s)
print('ok')
