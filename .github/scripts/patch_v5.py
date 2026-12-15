import io
p='cpp/neuralnet/eigenbackend.cpp'
s=io.open(p,encoding='utf-8').read()
old='    if(rc != 1) gpuOk = false;'
new='''    if(rc != 1) gpuOk = false;
    if(gpuOk) {
      float pmn = 1e9f, pmx = -1e9f;
      for(int i = 0; i < 225 * batchSize; i++) { float v = gpuPolicy[i]; if(v < pmn) pmn = v; if(v > pmx) pmx = v; }
      if(pmx - pmn < 1e-7f) gpuOk = false;
    }'''
assert old in s, 'anchor not found'
s=s.replace(old,new,1)
io.open(p,'w',encoding='utf-8').write(s)
print('patched policy fallback')
