import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
g=load('docs/wasm/gpu-worker-b10gomoku-v2.js')
import re
g=re.sub(r"if\(self\.__pN<=4\)self\.postMessage\(\{type:'gpu-debug',text:.*?\}\);", "if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out '+F32[polOff]+','+F32[valOff+1]});", g, flags=re.S)
if "text:'port out " not in g and "text:'port out '+" not in g:
    g=g.replace("if(self.__pN<=4)", "if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port out ok'});if(false)")
save('docs/wasm/gpu-worker-b10gomoku-v2.js',g)
print('ok', "F32[polOff]" in g)
