importScripts('dist/katago.js?v=rule1');
let M=null, ready=false, board=15;
let gpuWorker=null, GPUReady=false, SAB=null, CTRL=null, F32=null;
const GPU_IN=4, MAXB=16;
const SP_STRIDE=22*225, POL_STRIDE=225, VAL_STRIDE=3;
let GL_STRIDE=39, GL_IN=39, gpuError='';
const enc=new TextEncoder();
function cstr(s){const p=M._malloc(s.length*3+8);M.HEAPU8.set([...enc.encode(s),0],p);return p;}
self.kgGpuEval=function(spatialPtr,globalPtr,n,policyPtr,valuePtr){
  if(!GPUReady||!CTRL||!M) return 0;
  if(n>1 && !self._loggedBatch){self._loggedBatch=1;postMessage({type:'debug',text:'kg batch n='+n});console.log('[kg] batch n='+n);}
  while(Atomics.compareExchange(CTRL,0,0,1)!==0){ if(Atomics.wait(CTRL,0,1,20)==='timed-out'){} }
  try{
    const nb = Math.max(1, Math.min(MAXB, n|0));
    for(let i=0;i<nb;i++){
      F32.set(M.HEAPF32.subarray((spatialPtr>>2)+SP_STRIDE*i,(spatialPtr>>2)+SP_STRIDE*(i+1)),GPU_IN+SP_STRIDE*i);
      const gd=GPU_IN+SP_STRIDE*nb+GL_STRIDE*i;
      F32.fill(0,gd,gd+GL_STRIDE);
      F32.set(M.HEAPF32.subarray((globalPtr>>2)+GL_IN*i,(globalPtr>>2)+GL_IN*(i+1)),gd);
    }
    const polOff=GPU_IN+SP_STRIDE*nb+GL_STRIDE*nb;
    const valOff=polOff+POL_STRIDE*nb;
    Atomics.store(CTRL,2,0);
    gpuWorker.postMessage({type:'eval',batch:nb});
    const r=Atomics.wait(CTRL,2,0,180000);
    if(r==='timed-out'||Atomics.load(CTRL,2)!==1){return 0;}
    M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2);
    M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2);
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
      GL_STRIDE=39; GL_IN=Number(d.globalIn)||(d.nnWorker==='gpu-b10'?19:39);
      postMessage({type:'progress',pct:d.modelBuffer?88:2,text:'启动神经网络后端…'});
      if(navigator.gpu && d.nnWorker !== 'eigen'){
        try{
          gpuWorker=new Worker(d.nnWorker==='onnx'?'onnx-worker.js?v=20261212nano4':(d.nnWorker==='gpu-b10'?'gpu-worker-b10.js?v=20261213a':'gpu-worker.js?v=20261212b10'));
          await new Promise((res,rej)=>{
            const tm=setTimeout(()=>rej(new Error('GPU init timeout')),120000);
            gpuWorker.onmessage=(ev)=>{
              console.log('[gpu]',ev.data.type,ev.data.text||'');
              if(ev.data.type==='ready'){clearTimeout(tm);res();}
              else if(ev.data.type==='error'){clearTimeout(tm);rej(new Error(ev.data.error));}
              else if(ev.data.type==='gpu-debug'||ev.data.type==='bench'){postMessage(ev.data);}
            };
            gpuWorker.onerror=(ev)=>{clearTimeout(tm);rej(new Error(ev.message||'gpu worker error'));};
            gpuWorker.postMessage({type:'init'});
          });
          const sab=new SharedArrayBuffer((4+MAXB*(SP_STRIDE+GL_STRIDE+POL_STRIDE+VAL_STRIDE))*4+16);
          CTRL=new Int32Array(sab,0,4);F32=new Float32Array(sab,0);
          gpuWorker.postMessage({type:'sab',sab});
          GPUReady=true;
          postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'神经网络已就绪'});
        }catch(err){gpuError=String(err&&err.message||err).slice(0,160);postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'神经网络不可用: '+gpuError});console.error('[kg] nn init failed',err&&err.stack||err);gpuWorker=null;GPUReady=false;}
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
      M=await createKataGo({mainScriptUrlOrBlob:new URL('dist/katago.js?v='+KB,self.location.href).href,locateFile:f=>new URL('dist/'+f+'?v='+KB,self.location.href).href,print:m=>console.log('[kata]',m),printErr:m=>console.error('[kata]',m)});
      const mpath=d.modelIsText?'/model.txt.gz':'/model.bin.gz';
      M.FS.writeFile(mpath,mb);M.FS.writeFile('/gtp.cfg',cfg);
      postMessage({type:'progress',pct:94,text:'加载搜索基线模型…'});
      const ruleId = d.rule || 'freestyle';
      const rc=M.ccall('kg_init','number',['string','string','number','number','string'],[mpath,'/gtp.cfg',board,Math.min(8,Math.max(1,Number(d.threads)||8)),ruleId]);
      if(rc!==0){postMessage({type:'error',error:M.ccall('kg_last_error','string',[],[])});return;}
      if(GPUReady && gpuWorker){ gpuWorker.postMessage({type:'wasm', buffer:M.HEAPF32.buffer}); gpuWorker.postMessage({type:'bench',n:16}); await new Promise(r=>setTimeout(r,260)); }
      M.ccall('kg_set_gpu_enabled','number',['number'],[GPUReady?1:0]);
      if(GPUReady){ try{ M.ccall('kg_genmove','string',['string','number','number','number'],['',2,0.6,0]); }catch(_){} }
      ready=true;postMessage({type:'ready',backend:GPUReady?(d.nnWorker==='onnx'?'ONNX':(d.nnWorker==='gpu-b10'?'WEBGPU-B10':'WEBGPU')):'EIGEN',gpuError});return;
    }
    if(d.type==='genmove'||d.type==='hint'){
      if(!ready){postMessage({type:'result',req:d.req,error:'not ready'});return;}
      const t0=performance.now();
      const apply=d.type==='genmove'?1:0;
      const raw=M.ccall('kg_genmove','string',['string','number','number','number'],[d.moves||'',d.color||2,Number(d.seconds)||3,apply]);
      let result;try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
      result.req=d.req;result.kind=d.type==='hint'?'hint':'move';result.elapsed=Math.round(performance.now()-t0);
      if(result.error)result.error=String(result.error).slice(0,200);
      postMessage({type:'result',...result});
      return;
    }
  }catch(err){postMessage({type:'error',error:String(err&&err.stack||err)});}
};
