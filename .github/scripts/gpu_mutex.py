import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
p='cpp/neuralnet/eigenbackend.cpp'
s=load(p)
if 'g_kgGpuMutex' not in s:
    lines=s.split('\n')
    idx=0
    for i,l in enumerate(lines[:80]):
        if l.startswith('#include') or l.startswith('#pragma'): idx=i+1
    lines.insert(idx, 'static std::mutex g_kgGpuMutex;')
    for i,l in enumerate(lines):
        if 'std::mutex' in l and '#include <mutex>' not in s:
            lines.insert(0,'#include <mutex>'); break
    s='\n'.join(lines)
    s=s.replace('  int rc = kg_webgpu_eval(sp, gl, batchSize, gpuPolicy.data(), gpuValue.data());','  std::lock_guard<std::mutex> gpuLock(g_kgGpuMutex);\n  int rc = kg_webgpu_eval(sp, gl, batchSize, gpuPolicy.data(), gpuValue.data());')
    s=s.replace('    int rc = kg_webgpu_eval(inputBuffers->spatialInput.data(), inputBuffers->globalInput.data(),\n                           batchSize, gpuPolicy.data(), gpuValue.data());','    std::lock_guard<std::mutex> gpuLock(g_kgGpuMutex);\n    int rc = kg_webgpu_eval(inputBuffers->spatialInput.data(), inputBuffers->globalInput.data(),\n                           batchSize, gpuPolicy.data(), gpuValue.data());')
    save(p,s)
print('mutex', s.count('g_kgGpuMutex'))
