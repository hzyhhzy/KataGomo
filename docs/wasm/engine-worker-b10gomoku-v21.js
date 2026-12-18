importScripts('dist/gpu/katago.js?v=rule1');
let M=null, ready=false, board=15;
let LAST_N=1, gpuWorker=null, gpuSAB=null, GPUReady=false, SAB=null, CTRL=null, F32=null;
const GPU_IN=4, MAXB=16;
const SP_STRIDE=22*225, GL_STRIDE=39, POL_STRIDE=225, VAL_STRIDE=3;
const enc=new TextEncoder();
function cstr(s){const p=M._malloc(s.length*3+8);M.HEAPU8.set([...enc.encode(s),0],p);return p;}
self.kgGpuEval=function(spatialPtr,globalPtr,n,policyPtr,valuePtr){
  if(!GPUReady||!CTRL||!M) return 0;
  if(n>1 && !self._loggedBatch){self._loggedBatch=1;console.log('[kg] batch n='+n);}
  while(Atomics.compareExchange(CTRL,0,0,1)!==0){
    if(Atomics.wait(CTRL,0,1,20)==='timed-out'){}
  }
  try{
    const nb = Math.max(1, Math.min(MAXB, n|0)); LAST_N=nb;
    const sp0=spatialPtr>>2; for(let bi=0;bi<nb;bi++){for(let pp=0;pp<225;pp++){for(let cc=0;cc<22;cc++){F32[GPU_IN+bi*SP_STRIDE+cc*225+pp]=M.HEAPF32[sp0+bi*SP_STRIDE+cc*225+pp];}}}
    try{if(!self.__inpLog){self.__inpLog=1;let s=0;for(let i=0;i<22*225;i++)s+=Math.abs(M.HEAPF32[sp0+i]);self.__inpSum=s;postMessage({type:'debug',text:'inp sum='+s.toFixed(3)+' a='+M.HEAPF32[sp0]+','+M.HEAPF32[sp0+1]+' b='+M.HEAPF32[sp0+22]+','+M.HEAPF32[sp0+23]});}}catch(e){}
    F32.set(M.HEAPF32.subarray(globalPtr>>2,(globalPtr>>2)+GL_STRIDE*nb),GPU_IN+SP_STRIDE*nb);
    const polOff=GPU_IN+SP_STRIDE*nb+GL_STRIDE*nb;
    const valOff=polOff+POL_STRIDE*nb;
    Atomics.store(CTRL,2,0);
    gpuWorker.postMessage({type:'eval',batch:nb});
    const r=Atomics.wait(CTRL,2,0,180000);
    if(r==='timed-out'||Atomics.load(CTRL,2)!==1){return 0;}
    try{if(!self.__topLog){self.__topLog=1;let bi=0,bv=-1e9;for(let i=0;i<225;i++){let v=F32[polOff+i];if(v>bv){bv=v;bi=i;}}postMessage({type:'debug',text:'pol top='+bi+' v='+bv.toFixed(4)+' p0='+F32[polOff]+' val='+F32[valOff].toFixed(4)});}}catch(e){}
    M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2); try{if(!self.__polLog||self.__polLog<5){self.__polLog=(self.__polLog||0)+1;console.info('[gpuout]',F32[polOff],F32[polOff+1],M.HEAPF32[policyPtr>>2],M.HEAPF32[(policyPtr>>2)+1]);}}catch(e){}
    M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2); try{self.__gpuVal=[F32[valOff],F32[valOff+1],F32[valOff+2]];}catch(e){}
    return 1;
  } finally {
    Atomics.store(CTRL,2,0);
    Atomics.store(CTRL,0,0);
    Atomics.notify(CTRL,0);
  }
};
self.onmessage=async(e)=>{
  const d=e.data;
  try{
    if(d.type==='init'){
      board=d.board||15;
      postMessage({type:'progress',pct:d.modelBuffer?88:2,text:'启动神经网络后端…'});
      if(navigator.gpu){
        try{
          gpuWorker=new Worker(d.nnWorker==='onnx'?'onnx-worker.js?v=20261212nano4':(d.nnWorker==='gpu-b10'?'gpu-worker-b10-port-fix-gomoku-v2.js?v=v3n':'gpu-worker.js?v=20261212b10'));
          await new Promise((res,rej)=>{
            const tm=setTimeout(()=>rej(new Error('GPU init timeout')),120000);
            gpuWorker.onmessage=(ev)=>{
              console.log('[gpu]',ev.data.type,ev.data.text||'');
              if(ev.data.type==='gpu-debug'){postMessage({type:'progress',pct:95,text:ev.data.text});}else if(ev.data.type==='ready'){self.__gpuInfo='bytes='+ev.data.bytes+' gpuBytes='+ev.data.gpuBytes;clearTimeout(tm);res();}
              else if(ev.data.type==='error'){clearTimeout(tm);rej(new Error(ev.data.error));}
            };
            gpuWorker.onerror=(ev)=>{clearTimeout(tm);rej(new Error(ev.message||'gpu worker error'));};
            gpuWorker.postMessage({type:'init'});
          });
          const sab=gpuSAB=new SharedArrayBuffer((4+MAXB*(SP_STRIDE+GL_STRIDE+POL_STRIDE+VAL_STRIDE))*4+16);
          CTRL=new Int32Array(sab,0,4);F32=new Float32Array(sab,0);
          gpuWorker.postMessage({type:'sab',sab});
          GPUReady=true;
          postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'神经网络已就绪'});
        }catch(err){postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'神经网络不可用: '+String(err&&err.message||err).slice(0,120)});console.error('[kg] nn init failed',err&&err.stack||err);gpuWorker=null;GPUReady=false;}
      }
      let mb;
      if(d.modelBuffer){ mb=new Uint8Array(d.modelBuffer); }
      else{
        postMessage({type:'progress',pct:7,text:'下载模型权重…'});
        const r=await fetch(d.model);
        const total=+(r.headers.get('content-length')||0);
        const chunks=[];let got=0;
        if(r.body){const reader=r.body.getReader();while(true){const {done,value}=await reader.read();if(done)break;chunks.push(value);got+=value.length;if(total)postMessage({type:'progress',pct:5+Math.round(got/total*80),text:`下载权重 ${Math.round(got/1048576)} / ${Math.round(total/1048576)} MB`});}}
        else chunks.push(new Uint8Array(await r.arrayBuffer()));
        mb=new Uint8Array(got);let o=0;for(const c of chunks){mb.set(c,o);o+=c.length;}
      }
      postMessage({type:'progress',pct:d.modelBuffer?92:88,text:'配置运行时…'});
      const KB='rule1';
      const cfg=await (await fetch(d.cfg+'?v='+KB)).text();
      M=await createKataGo({kgGpuSAB:gpuSAB,kgGpuCtrl:8,mainScriptUrlOrBlob:new URL('dist/gpu/katago.js?v='+KB,self.location.href).href,locateFile:f=>new URL((f==='katago.wasm'?'dist/gpu/':'dist/')+f+'?v='+KB,self.location.href).href,print:m=>console.log('[kata]',m),printErr:m=>console.error('[kata]',m)});
      M.kgGpuEval=self.kgGpuEval; M.kgGpuEvalCalls=self.kgGpuEvalCalls; const mpath=d.modelIsText?'/model.txt.gz':'/model.bin.gz';
      M.__kgGpuSAB=gpuSAB; M.kgGpuCtrl=8; M.__kgGpuWorker=gpuWorker; self.__kgGpuSAB=gpuSAB; self.__kgGpuWorker=gpuWorker;try{postMessage({type:'progress',pct:95,text:'mainSAB='+(M.__kgGpuSAB?1:0)+' ctor='+(typeof createKataGo)});}catch(e){}
      if(!M.FS){postMessage({type:'error',error:'M.FS missing'});return;}M.FS.writeFile(mpath,mb);M.FS.writeFile('/gtp.cfg',cfg);let __mlen=-1;try{__mlen=M.FS.readFile(mpath).length;}catch(e){}if(__mlen!==mb.length){postMessage({type:'error',error:'modelLen mismatch '+__mlen+' vs '+mb.length});return;}
      postMessage({type:'progress',pct:94,text:'加载搜索基线模型…'});
      const ruleId = d.rule || 'freestyle';
      const rc=M.ccall('kg_init','number',['string','string','number','number','string'],[mpath,'/gtp.cfg',board,Math.min(16,Math.max(1,Number(d.threads)||8)),ruleId]);
      if(rc!==0){postMessage({type:'error',error:M.ccall('kg_last_error','string',[],[])});return;}
      if(GPUReady && gpuWorker) gpuWorker.postMessage({type:'wasm', buffer:M.HEAPF32.buffer});
      self.Module=M; self.Module.kgGpuEval=self.kgGpuEval; M.kgGpuEval=self.kgGpuEval;
    try{postMessage({type:'debug',text:'modFn='+(typeof self.Module.kgGpuEval)+' mFn='+(typeof M.kgGpuEval)});}catch(e){}
      setInterval(()=>{try{postMessage({type:'progress',pct:95,text:'ack='+(M.__kgSabAck||0)});}catch(e){}},500);ready=true;postMessage({type:'ready',backend:GPUReady?(d.nnWorker==='onnx'?'ONNX':(d.nnWorker==='gpu-b10'?'WEBGPU-B10':'WEBGPU')):'EIGEN'});return;
    }
    if(d.type==='reset'){ if(ready&&M){ try{M.ccall('kg_reset','number',[],[]);postMessage({type:'reset-ok'});}catch(e){postMessage({type:'reset-err',error:String(e)});} } return; }
    if(d.type==='genmove'||d.type==='hint'){
      if(!ready){postMessage({type:'result',req:d.req,error:'not ready'});return;}
      const t0=performance.now();
      const apply=d.type==='genmove'?1:0;
      const raw=M.ccall('kg_genmove','string',['string','number','number','number'],[d.moves||'',d.color||2,Number(d.seconds)||3,apply]);
      try{postMessage({type:'debug',text:'gpuCalls='+(M.kgGpuEvalCalls||0)+' ready='+(GPUReady?1:0)+' fn='+(typeof self.Module.kgGpuEval)+' mfn='+(typeof M.kgGpuEval)+' n='+LAST_N+' info='+(self.__gpuInfo||'')+' sp='+(function(){try{return M.ccall('kg_dbg_spatial_sum','number',[],[]).toFixed(3)}catch(e){return 'err'}})()+' row='+(function(){try{return M.ccall('kg_dbg_row_sum','number',[],[]).toFixed(3)}catch(e){return 'err'}})()+' val='+((self.__gpuVal||[]).map(function(x){return (+x).toFixed(3)}).join(','))});}catch(e){}
      try{const nb=LAST_N||1; const polOff=GPU_IN+SP_STRIDE*nb+GL_STRIDE*nb; let aa=[]; for(let i=0;i<225;i++)aa.push([F32[polOff+i],i]); aa.sort((a,b)=>b[0]-a[0]); console.info('[pol]',JSON.stringify(aa.slice(0,8)));}catch(e){console.log('[polerr]',String(e));}
      try{postMessage({type:'progress',pct:95,text:'sab3='+Atomics.load(CTRL,3)});}catch(e){}
      let result;try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
      result.req=d.req;result.kind=d.type==='hint'?'hint':'move';result.elapsed=Math.round(performance.now()-t0);
      if(result.error)result.error=String(result.error).slice(0,200);
      postMessage({type:'result',...result});
      return;
    }
  }catch(err){postMessage({type:'error',error:String(err&&err.stack||err)});}
};
