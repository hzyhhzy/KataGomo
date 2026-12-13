p='docs/wasm/gpu-worker-b10gomoku-v2.js'
s=open(p,encoding='utf-8').read().replace('\r\n','\n')
lines=s.split('\n')
for i,ln in enumerate(lines):
    if ln.strip()=='await Promise.all(jobs);' and i+1<len(lines) and lines[i+1].strip()=='}' and i+2<len(lines) and lines[i+2].strip().startswith('if(self.__pN'):
        del lines[i+1]
        print('removed extra brace at',i+1)
        break
s='\n'.join(lines)
open(p,'w',encoding='utf-8',newline='\n').write(s)
for f in ['docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js','docs/wasm/b10gpu.html']:
    t=open(f,encoding='utf-8').read()
    t=t.replace('gpu-worker-b10gomoku-v2.js?v=v3r','gpu-worker-b10gomoku-v2.js?v=v3t')
    t=t.replace('gpu-worker-b10gomoku-v2.js?v=v3s','gpu-worker-b10gomoku-v2.js?v=v3t')
    t=t.replace('gpu-worker-b10-port-fix-gomoku-v2.js?v=v3r','gpu-worker-b10-port-fix-gomoku-v2.js?v=v3t')
    t=t.replace('gpu-worker-b10-port-fix-gomoku-v2.js?v=v3s','gpu-worker-b10-port-fix-gomoku-v2.js?v=v3t')
    t=t.replace('engine-worker-b10gomoku-v2.js?v=v3r','engine-worker-b10gomoku-v2.js?v=v3t')
    t=t.replace('engine-worker-b10gomoku-v2.js?v=v3s','engine-worker-b10gomoku-v2.js?v=v3t')
    open(f,'w',encoding='utf-8',newline='\n').write(t)
