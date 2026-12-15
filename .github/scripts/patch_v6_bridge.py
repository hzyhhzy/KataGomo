import io
p='cpp/wasm_bridge.cpp'
s=io.open(p,encoding='utf-8').read()
if 'kg_dbg_spatial_sum' not in s:
    s += '''\nextern "C" {\nextern double g_kgSpatialSum;\nextern double g_kgRowSum;\n}\nextern "C" double kg_dbg_spatial_sum() { return g_kgSpatialSum; }\nextern "C" double kg_dbg_row_sum() { return g_kgRowSum; }\n'''
io.open(p,'w',encoding='utf-8').write(s)
p='cpp/CMakeLists.txt'
s=io.open(p,encoding='utf-8').read()
if '_kg_dbg_spatial_sum' not in s:
    # append to the exported functions list if present, else emit linker export flag line near end
    s=s.replace('_kg_reset', '_kg_reset,\n  _kg_dbg_spatial_sum,\n  _kg_dbg_row_sum',1)
io.open(p,'w',encoding='utf-8').write(s)
print('bridge ok', '_kg_dbg_spatial_sum' in s)
