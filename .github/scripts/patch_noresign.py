import io,glob
for p in glob.glob('docs/wasm/dist/gtp-wasm-nn*.cfg'):
    s=io.open(p,encoding='utf-8').read()
    if 'allowResignation = true' in s:
        s=s.replace('allowResignation = true','allowResignation = false')
        io.open(p,'w',encoding='utf-8').write(s)
        print('patched',p)
