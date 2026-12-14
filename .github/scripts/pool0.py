import io
def load(p):
    with io.open(p,encoding='utf-8') as f: return f.read()
def save(p,s):
    with io.open(p,'w',encoding='utf-8') as f: f.write(s)
p='.github/workflows/build-gpu-pthread.yml'
s=load(p)
s=s.replace('-sPTHREAD_POOL_SIZE=16','-sPTHREAD_POOL_SIZE=0')
save(p,s)
print('pool0', 'PTHREAD_POOL_SIZE=0' in s)
