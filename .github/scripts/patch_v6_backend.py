import io
p='cpp/neuralnet/eigenbackend.cpp'
s=io.open(p,encoding='utf-8').read()
if 'g_kgSpatialSum' not in s:
    anchor='static bool g_wasmGpuEnabled = true;'
    s=s.replace(anchor, anchor+'\n\nextern "C" { double g_kgSpatialSum = 0; double g_kgRowSum = 0; }',1)
    old='    int rc = kg_webgpu_eval(inputBuffers->spatialInput.data(), inputBuffers->globalInput.data(),\n                           batchSize, gpuPolicy.data(), gpuValue.data());'
    new='''    { double s1=0; size_t n1=inputBuffers->singleInputElts*(size_t)batchSize; for(size_t i=0;i<n1;i++) s1+=fabs(inputBuffers->spatialInput[i]); g_kgSpatialSum=s1; }
    { double s2=0; size_t n2=(size_t)numSpatialFeatures*nnXLen*nnYLen; for(size_t i=0;i<n2;i++) s2+=fabs(inputBufs[0]->rowSpatial[i]); g_kgRowSum=s2; }
''' + old
    assert old in s, 'gpu call anchor missing'
    s=s.replace(old,new,1)
io.open(p,'w',encoding='utf-8').write(s)
print('backend ok', 'g_kgSpatialSum' in s)
