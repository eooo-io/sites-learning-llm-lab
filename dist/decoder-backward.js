// Vector-Jacobian products through the same forward pass used by the layer explorer.
function backProject(x, weight, upstream, gradWeight) {
  return x.map((v,i)=>{
    let dx=0;
    for(let j=0;j<upstream.length;j++){
      gradWeight[i][j]+=v*upstream[j];
      dx+=weight[i][j]*upstream[j];
    }
    return dx;
  });
}
function backRms(x, z, upstream) {
  const scale=Math.sqrt(dot(x,x)/x.length+1e-5);
  const average=dot(upstream,z)/x.length;
  return z.map((value,i)=>(upstream[i]-value*average)/scale);
}
function decoderGradient(tokens,target,m=decoderWeights) {
  const tape=[], stages=runDecoder(tokens,m,tape);
  const output=stages.at(-1), probs=distribution(output.logits);
  const dz=probs.map((p,i)=>p-Number(i===target));
  const grad={};
  for(const [name,matrix] of Object.entries(m)){
    if(name!=='vocab')grad[name]=matrix.map(row=>row.map(()=>0));
  }
  const zeros=()=>tokens.map(()=>Array(8).fill(0));
  let dx=zeros();
  const last=tokens.length-1;
  dx[last]=backRms(output.before,output.after,backProject(output.after,m.readout,dz,grad.readout));
  const signals=[dx[last].slice()];
  for(let b=tape.length-1;b>=0;b--){
    const t=tape[b];
    const dy=dx.map((g,i)=>{
      const da=backProject(t.features[i],m[b+'down'],g,grad[b+'down']);
      const dpre=da.map((value,j)=>t.features[i][j]>0?value:0);
      const dn=backProject(t.ffnInputs[i],m[b+'up'],dpre,grad[b+'up']);
      return sumRows(g,backRms(t.attended[i],t.ffnInputs[i],dn));
    });
    signals.push(dy[last].slice());
    const dq=zeros(),dk=zeros(),dv=zeros();
    for(let i=0;i<tokens.length;i++){
      const dm=backProject(t.contexts[i],m[b+'o'],dy[i],grad[b+'o']);
      t.allWeights[i].forEach((weights,h)=>{
        const start=h*4;
        const da=weights.map((_,j)=>dot(dm.slice(start,start+4),t.values[j].slice(start,start+4)));
        const avg=dot(weights,da);
        weights.forEach((a,j)=>{
          const dscore=a*(da[j]-avg)/2;
          for(let d=start;d<start+4;d++){
            dq[i][d]+=dscore*t.keys[j][d];
            dk[j][d]+=dscore*t.queries[i][d];
            dv[j][d]+=a*dm[d];
          }
        });
      });
    }
    dx=dy.map((g,i)=>{
      let dn=Array(8).fill(0);
      for(const [key,gradient] of [['q',dq],['k',dk],['v',dv]]){
        dn=sumRows(dn,backProject(t.normalized[i],m[b+key],gradient[i],grad[b+key]));
      }
      return sumRows(g,backRms(t.incoming[i],t.normalized[i],dn));
    });
    signals.push(dx[last].slice());
  }
  tokens.forEach((word,i)=>{
    const id=Math.max(0,m.vocab.indexOf(word));
    grad.embed[id]=sumRows(grad.embed[id],dx[i]);
  });
  return {probs,grad,dz,signals};
}
function decoderUpdate(grad,rate,m=decoderWeights) {
  const updated={vocab:m.vocab};
  for(const [name,g] of Object.entries(grad)){
    updated[name]=g.map((row,i)=>row.map((value,j)=>m[name][i][j]-rate*value));
  }
  return updated;
}
