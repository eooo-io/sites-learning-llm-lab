importScripts('model.js','attention.js','decoder.js','decoder-backward.js','course-model.js');
let parts,config,training,validation,history,decision;
function snapshot(m,epoch){
  const probe=animal=>courseForecast(m,['the',animal,'near','the','gate']);
  const barks=m.vocab.indexOf('barks')-1;
  return {epoch,train:courseLoss(m,training),val:courseLoss(m,validation),dog:probe('dog')[barks],cat:probe('cat')[barks]};
}
self.onmessage=({data})=>{
  try{
    if(data.type==='start'){
      config=data.config;decision=null;
      parts=teachingCorpus(config.corpus);
      const initial=freshDecoder(parts.train,config.seed);
      training=coursePairs(parts.train,initial.vocab);validation=coursePairs(parts.validation,initial.vocab);
      history=[[initial],[initial]];
      for(let e=0;e<=config.epochs;e++){
        const frames=history.map((h,i)=>{
          if(e)h.push(trainCourseEpoch(h[e-1],training,config.rates[i],config.seed,e));
          return snapshot(h[e],e);
        });
        self.postMessage({type:'epoch',frames,pairs:training.length});
      }
      self.postMessage({type:'ready'});
    }else if(data.type==='decide'&&!decision){
      const {arm,epoch,reason}=data;
      const m=history[arm][epoch],pairs=coursePairs(parts.test,m.vocab);
      decision={arm,epoch,reason,testLoss:courseLoss(m,pairs),testTokens:pairs.length};
      const ids=epochOrder(training.length,config.seed,1).slice(0,4),[prefix,target]=training[ids[0]];
      const firstBatch=ids.map(i=>training[i]),initial=history[0][0];
      const oneStep=trainCourseEpoch(initial,firstBatch,config.rates[arm],config.seed,1);
      self.postMessage({type:'decision',decision,report:{config,decision,corpus:parts,initial:history[0][0],selected:m,parity:{prefix,target,firstBatch,oneStepProb:courseForecast(oneStep,prefix),initialProb:courseForecast(history[0][0],prefix),selectedProb:courseForecast(m,prefix)}}});
    }else if(data.type==='generate'&&decision){
      const m=history[decision.arm][decision.epoch],seq=['the',data.animal],random=randomStream(data.seed);
      for(let i=0;i<12;i++){
        const p=courseForecast(m,seq);let r=random();let pick=p.findIndex(x=>(r-=x)<=0);
        seq.push(m.vocab[1+(pick<0?p.length-1:pick)]);if(seq.at(-1)==='.')break;
      }
      self.postMessage({type:'sample',text:seq.join(' ').replace(' .','.')});
    }
  }catch(error){self.postMessage({type:'error',message:error.message})}
};
