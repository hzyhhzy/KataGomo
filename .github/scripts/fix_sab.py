import re, os
p='docs/wasm/gpu-worker-b10gomoku-v2.js'
s=open(p,encoding='utf-8').read()
old='    await Promise.all(jobs);'
new=old+'''
    if (F32 && msg.policy !== undefined) {
      const po = GPU_IN + SP_STRIDE*n + GL_STRIDE*n;
      const vo = po + POL_STRIDE*n;
      for (let i=0;i<n;i++) {
        for (let k=0;k<225;k++) F32[po+i*225+k] = jobs[i].outPolicy[k];
        for (let k=0;k<3;k++) F32[vo+i*3+k] = jobs[i].outValue[k];
      }
    }'''
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8').write(s)
for f in ['docs/wasm/engine-worker-b10gomoku-v2.js','docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js','docs/wasm/b10gpu.html']:
    t=open(f,encoding='utf-8').read()
    t=t.replace('gpu-worker-b10gomoku-v2.js?v=v3e','gpu-worker-b10gomoku-v2.js?v=v3n')
    t=t.replace('gpu-worker-b10gomoku-v2.js?v=v3g','gpu-worker-b10gomoku-v2.js?v=v3n')
    t=t.replace('gpu-worker-b10-port-fix-gomoku-v2.js?v=v3e','gpu-worker-b10-port-fix-gomoku-v2.js?v=v3n')
    t=t.replace('gpu-worker-b10-port-fix-gomoku-v2.js?v=v3g','gpu-worker-b10-port-fix-gomoku-v2.js?v=v3n')
    t=t.replace('engine-worker-b10gomoku-v2.js?v=v3e','engine-worker-b10gomoku-v2.js?v=v3n')
    t=t.replace('engine-worker-b10gomoku-v2.js?v=v3g','engine-worker-b10gomoku-v2.js?v=v3n')
    open(f,'w',encoding='utf-8').write(t)
