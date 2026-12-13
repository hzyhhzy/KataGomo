import gzip, json, numpy as np, os, struct, sys

SRC=sys.argv[1]
OUT=sys.argv[2]
OUTF=sys.argv[3]

b=gzip.open(SRC,'rb').read()
pos=0
def token():
    global pos
    while pos < len(b) and b[pos] in b' \n\r\t':
        pos += 1
    s=pos
    while pos < len(b) and b[pos] not in b' \n\r\t':
        pos += 1
    return b[s:pos].decode('ascii')
def marker():
    global pos
    while pos < len(b) and b[pos] in b' \n\r\t':
        pos += 1
    if b[pos:pos+5] != b'@BIN@':
        raise ValueError('expected @BIN@ at %d: %r' % (pos, b[pos:pos+20]))
    pos += 5
def floats(n):
    global pos
    a=np.frombuffer(b[pos:pos+n*4],dtype='<f4').astype(np.float32).copy()
    pos += n*4
    if a.size != n: raise ValueError('short floats')
    return a

weights={}; raw=[]; total=0
def add(name,a):
    global total
    a=np.asarray(a,dtype=np.float32).reshape(-1)
    weights[name]={'off':int(total),'n':int(a.size)}
    raw.append(a); total += a.size

def conv():
    name=token()
    y=int(token()); x=int(token()); ic=int(token()); oc=int(token()); dy=int(token()); dx=int(token())
    marker(); a=floats(y*x*ic*oc)
    a=a.reshape(y,x,ic,oc).transpose(3,2,0,1).reshape(-1)
    add(name,a)
    return {'name':name,'y':y,'x':x,'ic':ic,'oc':oc}
def matmul():
    name=token(); ic=int(token()); oc=int(token())
    marker(); a=floats(ic*oc)
    a=a.reshape(ic,oc).T.reshape(-1)
    add(name,a)
    return {'name':name,'ic':ic,'oc':oc}
def bias():
    name=token(); n=int(token()); marker(); a=floats(n); add(name,a)
    return {'name':name,'n':n}
def bn():
    name=token(); c=int(token()); eps=float(token()); hs=int(token()); hb=int(token())
    marker(); mean=floats(c)
    marker(); var=floats(c)
    if hs: marker(); scale=floats(c)
    else: scale=np.ones(c,dtype=np.float32)
    if hb: marker(); biasv=floats(c)
    else: biasv=np.zeros(c,dtype=np.float32)
    folded_scale = scale / np.sqrt(var + eps)
    folded_bias = biasv - mean * folded_scale
    add(name+'.scale',folded_scale); add(name+'.bias',folded_bias)
    return {'name':name,'c':c,'hasScale':hs,'hasBias':hb}
def act():
    name=token()
    kind='ACTIVATION_RELU'
    if version>=11 and version!=101:
        kind=token()
    return {'name':name,'kind':kind}

def conv_op(inp,out,cd,cin=None,cout=None,k=None,pad=None,acc=0):
    return {'op':'conv','in':inp,'out':out,'w':cd['name'],'cin':cin or cd['ic'],'cout':cout or cd['oc'],'k':k or cd['x'],'pad':pad if pad is not None else (cd['x']//2),'acc':acc}
def norm_op(inp,out,bd,actkind='MISH'):
    return {'op':'norm','in':inp,'out':out,'c':bd['c'],'scale':bd['name']+'.scale','bias':bd['name']+'.bias','act':actkind}
def mm_op(inp,out,md):
    return {'op':'matmul','in':inp,'out':out,'w':md['name'],'ic':md['ic'],'oc':md['oc']}
def add_op(inp,vec,out,c,p=225):
    return {'op':'addvec','in':inp,'vec':vec,'out':out,'c':c,'p':p}

ops=[]
def op(d): ops.append(d)
modelname=token(); version=int(token()); inputs=int(token()); globaln=int(token())
trunk_name=token(); nblocks=int(token()); tc=int(token()); midc=int(token()); regc=int(token()); dilc=int(token()); gpcol=int(token())
initial_conv=conv(); initial_mm=matmul()

op(conv_op('spatial','t0',initial_conv,cin=inputs,cout=tc,k=initial_conv['x'],pad=initial_conv['x']//2))
op(mm_op('global','gb0',initial_mm))
op(add_op('t0','gb0','trunk',tc,225))

blk_names=[]
for bi in range(nblocks):
    kind=token()
    if kind != 'nested_bottleneck_block': raise ValueError('outer kind '+kind)
    bname=token(); inner_n=int(token())
    pre_bn=bn(); pre_act=act(); pre_conv=conv()
    op(norm_op('trunk',f'pre{bi}',pre_bn))
    op(conv_op(f'pre{bi}',f'mid{bi}',pre_conv,cin=tc,cout=midc,k=pre_conv['x'],pad=pre_conv['x']//2))
    for j in range(inner_n):
        ikind=token()
        iname=token()
        if ikind=='ordinary_block':
            ibn=bn(); iact=act(); ic1=conv(); mbn=bn(); mact=act(); ic2=conv()
            op(norm_op(f'mid{bi}',f'a{bi}{j}',ibn))
            op(conv_op(f'a{bi}{j}',f't{bi}{j}',ic1,cin=midc,cout=midc,k=ic1['x'],pad=ic1['x']//2))
            op(norm_op(f't{bi}{j}',f'b{bi}{j}',mbn))
            op(conv_op(f'b{bi}{j}',f'mid{bi}',ic2,cin=midc,cout=midc,k=ic2['x'],pad=ic2['x']//2,acc=1))
        elif ikind=='gpool_block':
            ibn=bn(); iact=act()
            c1r=conv(); c1g=conv()
            gbn=bn(); gact=act(); gmm=matmul()
            mbn=bn(); mact=act(); fc=conv()
            gc=c1r['oc']
            op(norm_op(f'mid{bi}',f'a{bi}{j}',ibn))
            op(conv_op(f'a{bi}{j}',f'reg{bi}{j}',c1r,cin=midc,cout=gc,k=c1r['x'],pad=c1r['x']//2))
            op(conv_op(f'a{bi}{j}',f'gs{bi}{j}',c1g,cin=midc,cout=gc,k=c1g['x'],pad=c1g['x']//2))
            op(norm_op(f'gs{bi}{j}',f'gn{bi}{j}',gbn))
            op({'op':'gpool','in':f'gn{bi}{j}','out':f'gv{bi}{j}','c':gc,'p':225})
            op(mm_op(f'gv{bi}{j}',f'gbias{bi}{j}',gmm))
            op(add_op(f'reg{bi}{j}',f'gbias{bi}{j}',f'rm{bi}{j}',gc,225))
            op(norm_op(f'rm{bi}{j}',f'b{bi}{j}',mbn))
            op(conv_op(f'b{bi}{j}',f'mid{bi}',fc,cin=gc,cout=midc,k=fc['x'],pad=fc['x']//2,acc=1))
        else:
            raise ValueError('inner kind '+ikind)
    post_bn=bn(); post_act=act(); post_conv=conv()
    op(norm_op(f'mid{bi}',f'post{bi}',post_bn))
    op(conv_op(f'post{bi}','trunk',post_conv,cin=midc,cout=tc,k=post_conv['x'],pad=post_conv['x']//2,acc=1))
    blk_names.append(bname)

tip_bn=bn(); tip_act=act()
op(norm_op('trunk','tip',tip_bn))

ph_name=token()
p1=conv(); g1=conv(); g1bn=bn(); g1act=act(); gmm=matmul(); p1bn=bn(); p1act=act(); p2=conv(); passmm=matmul()
op(conv_op('tip','p1r',p1,cin=tc,cout=p1['oc'],k=p1['x'],pad=p1['x']//2))
op(conv_op('tip','g1s',g1,cin=tc,cout=g1['oc'],k=g1['x'],pad=g1['x']//2))
op(norm_op('g1s','g1n',g1bn))
op({'op':'gpool','in':'g1n','out':'gpoolv','c':g1['oc'],'p':225})
op(mm_op('gpoolv','pbias',gmm))
op(add_op('p1r','pbias','p1',p1['oc'],225))
op(norm_op('p1','p1n',p1bn))
op(conv_op('p1n','policy',p2,cin=p1['oc'],cout=1,k=p2['x'],pad=p2['x']//2))
passmm_name=passmm

vh_name=token()
v1=conv(); v1bn=bn(); v1act=act(); v2mm=matmul(); v2b=bias(); v2act=act(); v3mm=matmul(); v3b=bias()
sv3mm=matmul(); sv3b=bias(); own=conv()
op(conv_op('tip','v1s',v1,cin=tc,cout=v1['oc'],k=v1['x'],pad=v1['x']//2))
op(norm_op('v1s','v1n',v1bn))
op({'op':'vpool','in':'v1n','out':'vpoolv','c':v1['oc'],'p':225})
op(mm_op('vpoolv','v2r',v2mm))
op(add_op('v2r',v2b['name'],'v2',v2b['n'],1))
op({'op':'act','in':'v2','out':'v2a','c':v2b['n'],'p':1})
op(mm_op('v2a','v3r',v3mm))
op(add_op('v3r',v3b['name'],'value',3,1))

print('pos',pos,'len',len(b),'remaining',len(b)-pos)
print('ops',len(ops),'weights',len(weights),'floats',total)

arr=np.concatenate(raw)
f16=arr.astype(np.float16)
with gzip.open(OUTF,'wb',compresslevel=9) as f: f.write(f16.tobytes())
meta={'name':'gomoku_b10_freestyle15x_gpu_v2','version':version,'inputs':inputs,'global':globaln,'channels':tc,'blocks':nblocks,'policy':'policy','value':'value','weights':weights,'ops':ops}
json.dump(meta,open(OUT,'w'),ensure_ascii=False,separators=(',',':'))
print('json',os.path.getsize(OUT),'f16',os.path.getsize(OUTF),'nan',int(np.isnan(arr).sum()),'inf',int(np.isinf(arr).sum()),'min',float(np.nanmin(arr)),'max',float(np.nanmax(arr)))
