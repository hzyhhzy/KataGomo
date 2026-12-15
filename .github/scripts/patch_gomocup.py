import io
p='cpp/wasm_bridge.cpp'
s=io.open(p,encoding='utf-8').read()
old='TimeControls tc = TimeControls::absoluteTime((seconds > 0 ? seconds : 3.0) * 100.0);'
new='TimeControls tc = TimeControls::gomocupTime(1000000.0, seconds > 0 ? seconds : 3.0);'
assert old in s, 'time x100 anchor missing'
s=s.replace(old,new,1)
io.open(p,'w',encoding='utf-8').write(s)
print('gomocup per-move patch ok')
