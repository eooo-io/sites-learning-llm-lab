// A deterministic experiment uses separate seeds for initialization and epoch order.
function randomStream(seed){
  let state=seed>>>0;
  return ()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296};
}
function teachingCorpus(variant){
  const train=[],validation=[],test=[];
  const animals=[['dog','barks'],['cat','purrs'],['bird','sings'],['cow','moos']];
  const locations=['gate','door','tree','barn'];
  for(const [i,[animal,verb]] of animals.entries()){
    for(const [j,place] of locations.entries()){
      for(const [k,prep] of ['near','by'].entries()){
        const sentence=['the',animal,prep,'the',place,verb,'.'];
        // All token types are seen in training; exact sentence combinations are disjoint.
        const slot=(j-i+4)%4;
        if(slot===1&&k===0)validation.push(sentence);
        else if(slot===2&&k===1)test.push(sentence);
        else {
          train.push(sentence);
          if(variant==='dog-heavy'&&animal==='dog')train.push(sentence);
        }
      }
    }
  }
  return {train,validation,test};
}
function freshDecoder(train,seed){
  const vocab=['<unk>',...new Set(train.flat())], rand=randomStream(seed),m={vocab};
  const matrix=(a,b)=>Array.from({length:a},()=>Array.from({length:b},()=> (2*rand()-1)*Math.sqrt(3/a)));
  m.embed=matrix(vocab.length,8);
  for(let b=0;b<2;b++){
    for(const key of ['q','k','v','o'])m[b+key]=matrix(8,8);
    m[b+'up']=matrix(8,16);m[b+'down']=matrix(16,8);
  }
  m.readout=matrix(8,vocab.length-1);
  return m;
}
function coursePairs(lines,vocab){
  return lines.flatMap(line=>line.slice(1).map((word,i)=>[line.slice(0,i+1),vocab.indexOf(word)-1]));
}
function courseForecast(m,prefix){return distribution(runDecoder(prefix,m).at(-1).logits)}
function courseLoss(m,pairs){
  return -pairs.reduce((sum,[prefix,target])=>sum+Math.log(courseForecast(m,prefix)[target]),0)/pairs.length;
}
function epochOrder(n,seed,epoch){
  const ids=Array.from({length:n},(_,i)=>i), rand=randomStream(seed+epoch*7919);
  for(let i=n-1;i>0;i--){const j=Math.floor(rand()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]}
  return ids;
}
function trainCourseEpoch(m,pairs,rate,seed,epoch){
  const ids=epochOrder(pairs.length,seed,epoch), batch=4;
  for(let i=0;i<ids.length;i+=batch){
    const chunk=ids.slice(i,i+batch);
    let sum=null;
    for(const id of chunk){
      const [p,t]=pairs[id],g=decoderGradient(p,t,m).grad;
      if(!sum){sum=g;continue}
      for(const key of Object.keys(sum))sum[key].forEach((row,r)=>row.forEach((_,c)=>row[c]+=g[key][r][c]));
    }
    m=decoderUpdate(sum,rate/chunk.length,m);
  }
  return m;
}
