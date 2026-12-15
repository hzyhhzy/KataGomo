import io
p='docs/wasm/b10gpu.html'
s=io.open(p,encoding='utf-8').read()
anchor='  // start\n'
assert anchor in s, 'start anchor missing'
bridge = '''  // remote bridge for cross-engine testing (localStorage poll)
  setInterval(()=>{try{
    const cmdRaw=localStorage.getItem('kgCmd');
    if(cmdRaw){const cmd=JSON.parse(cmdRaw); if(cmd.id!==self.__kgCmdId){self.__kgCmdId=cmd.id;
      if(cmd.type==='new'){S.human=cmd.human||1;S.ai=cmd.ai||2;S.seconds=cmd.seconds||1;newGame();}
      else if(cmd.type==='move'){applyMove(cmd.x,cmd.y,cmd.c,true); if(cmd.ask!==false) askEngine('move');}
    }}
    const last=S.moves.length?S.moves[S.moves.length-1]:null;
    localStorage.setItem('kgState',JSON.stringify({ready:S.ready,thinking:S.thinking,gameOver:S.gameOver,turn:S.turn,ai:S.ai,human:S.human,moves:S.moves.map(m=>({x:m.x,y:m.y,c:m.c})),last:last?{x:last.x,y:last.y,c:last.c}:null}));
  }catch(e){}},100);
'''
s=s.replace(anchor, bridge+anchor,1)
s=s.replace('engine-worker-b10gomoku-v24.js','engine-worker-b10gomoku-v24.js?v=v35')
s=s.replace('?v=v34','?v=v35')
io.open(p,'w',encoding='utf-8').write(s)
print('bridge inserted', 'kgCmd' in s)
