import io,sys
h='docs/wasm/b10gpu.html'
t=io.open(h,encoding='utf-8').read()
if 'initWorker();\n    setStatus' in t or 'initWorker();\r\n    setStatus' in t:
  print('ALREADY')
else:
  old="function newGame() {\n    resetBoard();"
  if old not in t:
    old="function newGame() {\r\n    resetBoard();"
  if old not in t:
    print('MISS NEWGAME'); sys.exit(1)
  nl='\r\n' if '\r\n' in old else '\n'
  t=t.replace(old,"function newGame() {"+nl+"    resetBoard();"+nl+"    initWorker();",1)
io.open(h,'w',encoding='utf-8').write(t)
print('NEWGAME RESET')
