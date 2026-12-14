import io,re
h='docs/wasm/b10gpu.html'
t=io.open(h,encoding='utf-8').read()
t2=re.sub(r'(resetBoard\(\);\s*)(initWorker\(\);\s*)+', r'\1initWorker();\n', t, count=1)
io.open(h,'w',encoding='utf-8').write(t2)
print('DEDUP', t2.count('initWorker();'))
