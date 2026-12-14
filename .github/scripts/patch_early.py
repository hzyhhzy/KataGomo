import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
p='tools/patch_katago_sab.js'
s=load(p)
needle='self.__kgRawHit=(self.__kgRawHit||0)+1;'
early='if(typeof Module!=="undefined"&&typeof Module.kgGpuEval==="function"){Module.kgGpuEvalCalls=(Module.kgGpuEvalCalls||0)+1;return Module.kgGpuEval(spatial,global,n,policy,value)}if(typeof self!=="undefined"&&typeof self.kgGpuEval==="function"){self.kgGpuEvalCalls=(self.kgGpuEvalCalls||0)+1;return self.kgGpuEval(spatial,global,n,policy,value)}'+needle
if 'kgGpuEvalCalls=(Module.kgGpuEvalCalls||0)+1;return Module.kgGpuEval' not in s.split('const patched=')[1][:600]:
    s=s.replace(needle,early,1)
    save(p,s)
print('early', early in s)
