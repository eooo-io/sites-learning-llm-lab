const el=id=>document.getElementById(id);
let worker=null,frames=[],config,report=null,finished=false,locked=false;
const fmt=n=>n.toFixed(3), pct=n=>(100*n).toFixed(1)+'%';
function selection(){return {arm:+el('arm').value,epoch:+el('scrub').value}}
function inspect(){
  const {arm,epoch}=selection(), f=frames[epoch][arm];
  el('epochNumber').value=epoch;
  const rows=frames[epoch].map((r,i)=>'<tr><th>'+['A','B'][i]+'</th><td>'+fmt(r.train)+'</td><td>'+fmt(r.val)+'</td><td>'+pct(r.dog)+'</td><td>'+pct(r.cat)+'</td></tr>');
  el('metrics').innerHTML='<div class="scroll"><table><thead><tr><th>Recipe</th><th>Train loss</th><th>Validation loss</th><th>Dog probe</th><th>Cat probe</th></tr></thead><tbody>'+rows.join('')+'</tbody></table></div>';
  const max=Math.ceil(Math.max(...frames.flat().map(r=>r.val))),end=Math.max(1,frames.length-1);
  const x=i=>35+i*460/end,y=n=>130-110*n/max;
  el('curves').innerHTML='<p>Validation loss in nats · A solid · B dashed · lower is better</p><svg viewBox="0 0 520 155" role="img" aria-label="Validation loss for both recipes over the recorded epochs"><path d="M35 20v110h460" stroke="var(--eooo-muted)" fill="none"/><g font-size="12" fill="var(--eooo-secondary)"><text x="9" y="24">'+max+'</text><text x="9" y="132">0</text><text x="35" y="148">0</text><text x="230" y="148">Epoch</text><text x="480" y="148">'+(frames.length-1)+'</text></g>'+[0,1].map(i=>'<polyline fill="none" stroke="'+(i?'var(--eooo-accent)':'var(--eooo-foreground)')+'" stroke-width="2.5" stroke-dasharray="'+(i?'6 4':'none')+'" points="'+frames.map((pair,j)=>x(j)+','+y(pair[i].val)).join(' ')+'"/>').join('')+'<path d="M'+x(epoch)+' 10v120" stroke="var(--eooo-muted)" stroke-dasharray="2 3"/></svg>';
  el('selected').textContent='Selected: recipe '+['A','B'][arm]+', epoch '+epoch+', validation loss '+fmt(f.val)+' nats.';
  el('lock').disabled=!finished||locked||!el('reason').value.trim()||(finalMode&&(!el('comparison').value||!el('testMeaning').value));
}
function clearRun(){
  if(finalMode){for(const id of ['comparison','testMeaning']){el(id).disabled=false;el(id).value=''}}
  if(worker)worker.terminate();worker=null;frames=[];report=null;locked=false;finished=false;
  for(const id of ['history','choice','generation','reset'])el(id).hidden=true;
  for(const id of ['corpus','epochs','rateA','rateB','start','reason','arm','scrub','hypothesis'])el(id).disabled=false;
  el('reason').value='';el('decision').textContent='';el('nextChallenge').hidden=true;el('sampleText').textContent='';
  el('scrub').value=0;el('arm').value='0';el('progress').textContent='Ready to initialize random weights.';
}
el('reset').onclick=clearRun;
el('settings').onsubmit=e=>{
  e.preventDefault();if(worker)return;
  if(finalMode&&el('rateA').value===el('rateB').value){el('progress').textContent='Choose different learning rates for the final challenge.';return}
  if(finalMode&&!el('hypothesis').value.trim()){el('progress').textContent='Record a prediction before training.';return}
  config={seed:finalMode?crypto.getRandomValues(new Uint32Array(1))[0]:17,corpus:el('corpus').value,epochs:+el('epochs').value,rates:[+el('rateA').value,+el('rateB').value],hypothesis:el('hypothesis').value};
  for(const id of ['corpus','epochs','rateA','rateB','start','hypothesis'])el(id).disabled=true;
  el('reset').hidden=false;el('progress').textContent='Initializing random weights…';
  function failed(message){clearRun();el('progress').textContent='Training stopped. '+message}
  try{worker=new Worker('course-worker.js')}catch(error){failed(error.message);return}
  worker.onerror=e=>failed(e.message||'Worker unavailable.');
  worker.onmessage=({data})=>{
    if(data.type==='epoch'){
      const epoch=data.frames[0].epoch;
      const follow=+el('scrub').value>=frames.length-1;
      frames.push(data.frames);el('scrub').max=epoch;if(follow)el('scrub').value=epoch;
      el('history').hidden=false;el('progress').textContent='Epoch '+epoch+' / '+config.epochs+' · '+(epoch*data.pairs)+' training targets seen per recipe.';
      inspect();
    }else if(data.type==='ready'){finished=true;el('choice').hidden=false;inspect()}
    else if(data.type==='decision'){
      const d=data.decision;report={...data.report,history:frames};
      el('decision').textContent='Reserved test loss: '+fmt(d.testLoss)+' nats on '+d.testTokens+' next-token targets from four unseen sentences. Your recorded decision: '+d.reason;
      if(finalMode)gradeFinal(d);
      else el('nextChallenge').hidden=false;
      const saved=saveKeptCheckpoint(checkpointFromReport(report));
      el('keptStatus').textContent=saved?'Your selected weights are saved in this browser for the post-training lab.':'Browser storage is unavailable. Download this run and open it in the post-training lab.';
      el('generation').hidden=false;
    }else if(data.type==='sample')el('sampleText').textContent=data.text;
    else if(data.type==='error')failed(data.message);
  };
  worker.postMessage({type:'start',config});
};
el('arm').onchange=el('scrub').oninput=el('reason').oninput=inspect;
el('lock').onclick=()=>{
  if(locked||!finished||!el('reason').value.trim())return;
  locked=true;for(const id of ['arm','scrub','reason','lock'])el(id).disabled=true;
  if(finalMode){el('comparison').disabled=true;el('testMeaning').disabled=true}
  worker.postMessage({type:'decide',...selection(),reason:el('reason').value.trim()});
};
el('sample').onclick=()=>worker.postMessage({type:'generate',animal:el('animal').value,seed:crypto.getRandomValues(new Uint32Array(1))[0]});
el('download').onclick=()=>{
  if(!report)return;
  const url=URL.createObjectURL(new Blob([JSON.stringify(report)],{type:'application/json'})), link=document.createElement('a');
  link.href=url;link.download='llm-lab-run.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};

if(finalMode)setupFinal();
