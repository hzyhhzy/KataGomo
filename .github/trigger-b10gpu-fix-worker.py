import sys, pathlib
p=pathlib.Path(sys.argv[1])
s=p.read_text()
old="gpuWorker=new Worker(d.nnWorker==='onnx'?'onnx-worker.js?v=20261212nano4':(d.nnWorker==='gpu-b10'?'gpu-worker-b10.js?v=20261213a':'gpu-worker.js?v=20261212b10'));"
new="gpuWorker=new Worker(d.nnWorker==='onnx'?'onnx-worker.js?v=20261212nano4':(d.nnWorker==='gpu-b10'?'gpu-worker-b10.js?v=20261213a':'gpu-worker-b10gomoku.js?v=20261213'));"
if old not in s:
    print('old branch not found'); sys.exit(1)
s=s.replace(old,new)
p.write_text(s)
print('patched')
