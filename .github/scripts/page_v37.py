import io
src=io.open('docs/wasm/engine-worker-b10gomoku-v24.js',encoding='utf-8').read()
src=src.replace('gpu31','gpu32')
io.open('docs/wasm/engine-worker-b10gomoku-v25.js','w',encoding='utf-8').write(src)
p='docs/wasm/b10gpu.html'
s=io.open(p,encoding='utf-8').read()
s=s.replace('engine-worker-b10gomoku-v24.js?v=v35','engine-worker-b10gomoku-v25.js?v=v37')
s=s.replace('?v=v35','?v=v37')
io.open(p,'w',encoding='utf-8').write(s)
print('v25 worker and page v37', 'v=v37' in s)
