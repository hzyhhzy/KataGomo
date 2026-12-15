import io
p='cpp/wasm_bridge.cpp'
s=io.open(p,encoding='utf-8').read()
old='TimeControls tc = TimeControls::absoluteTime(seconds > 0 ? seconds : 3.0);'
new='TimeControls tc = TimeControls::absoluteTime((seconds > 0 ? seconds : 3.0) * 100.0);'
assert old in s, 'time anchor missing'
s=s.replace(old,new,1)
io.open(p,'w',encoding='utf-8').write(s)
print('time x100 patch ok')
