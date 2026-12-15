import io
p='cpp/wasm_bridge.cpp'
s=io.open(p,encoding='utf-8').read()
old='TimeControls tc = TimeControls::absoluteTime(seconds > 0 ? seconds : 3.0);'
new='double moveTime = seconds > 0 ? seconds : 3.0; TimeControls tc = TimeControls::fischerCappedTime(1000000.0, 0.0, 1000000.0, moveTime);'
assert old in s, 'time anchor missing'
s=s.replace(old,new,1)
io.open(p,'w',encoding='utf-8').write(s)
print('per-move cap patch ok')
