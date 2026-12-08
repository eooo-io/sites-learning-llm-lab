// A self-contained run keeps an independent copy of the trainable scores at every epoch.
function newCheckpointRun() {
  const m = makeModel('at dawn the moon rises\nat dusk the sun glows\nat dawn the moon rises\nat dusk the sun glows');
  m.held = pairs(['at dusk the moon glows','at dawn the sun rises'].map(line=>tokenize(line).map(t=>m.ids.get(t))));
  m.valid = m.held;
  return {model:m, frames:[captureEpoch(m)], best:0, selected:0, kept:null};
}

function captureEpoch(m) {
  return {
    scores:m.logits.map(row=>row.slice()),
    training:measure(m,m.train),
    validation:measure(m,m.valid)
  };
}

function extendCheckpoints(run, amount) {
  const stop = Math.min(200, run.model.epoch + amount);
  while (run.model.epoch < stop) {
    update(run.model,0);
    const frame=captureEpoch(run.model);
    run.frames.push(frame);
    if(frame.validation < run.frames[run.best].validation) run.best=run.model.epoch;
  }
  run.selected=run.model.epoch;
}

function checkpointChart(run) {
  const frames=run.frames, end=frames.length-1;
  const top=Math.ceil(2*Math.max(...frames.map(f=>Math.max(f.training,f.validation))))/2;
  const x=i=>38+318*i/Math.max(1,end), y=v=>147-128*v/top;
  const line=(key,color,dash)=>'<polyline points="'+frames.map((f,i)=>x(i)+','+y(f[key])).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+dash+'"/>';
  const selected=frames[run.selected];
  return '<svg class="checkpointPlot" role="img" aria-label="Training and validation loss over all recorded epochs. Cursor at epoch '+run.selected+'." viewBox="0 0 375 178">'+
    '<path d="M38 19v128h318M38 83h318" fill="none" stroke="var(--eooo-dark-border)"/>'+
    '<g fill="var(--eooo-dark-secondary)" font-size="12"><text x="8" y="23">'+top.toFixed(1)+'</text><text x="17" y="151">0</text><text x="36" y="168">0</text><text x="164" y="168">Epoch</text><text x="352" y="168" text-anchor="end">'+end+'</text></g>'+
    line('training','var(--eooo-paper)','none')+line('validation','var(--eooo-signal)','5 3')+
    '<path d="M'+x(run.selected)+' 12v137" stroke="var(--eooo-dark-muted)" stroke-dasharray="2 3"/>'+
    '<circle cx="'+x(run.selected)+'" cy="'+y(selected.training)+'" r="3" fill="var(--eooo-paper)"/><circle cx="'+x(run.selected)+'" cy="'+y(selected.validation)+'" r="3" fill="var(--eooo-signal)"/></svg>';
}

let checkpointRun;
function setupCheckpoints() {
  checkpointRun ??= newCheckpointRun();
  const c=$('controls'), out=$('result');
  c.innerHTML=button('ckTrain','Train 40 epochs')+button('ckOne','Train 1 epoch',true)+button('ckReset','Reset run',true)+
    '<label for="ckEpoch">Inspect epoch <output id="ckEpochNumber"></output></label><input type="range" min="0" step="1" id="ckEpoch">'+
    button('ckBest','Jump to lowest validation loss',true)+button('ckKeep','Keep this checkpoint',true)+
    '<p id="ckStatus" class="hint" aria-live="polite"></p><label for="ckRef">Compare inspected predictions with</label><select id="ckRef"><option value="best">Lowest validation loss</option><option value="latest">Latest trained epoch</option><option value="initial">Untrained model</option><option value="kept" disabled>My kept checkpoint</option></select>'+
    '<details><summary>Training and validation sentences</summary><p>Training uses “at dawn the moon rises” and “at dusk the sun glows” twice each. Validation uses “at dusk the moon glows” and “at dawn the sun rises” once each. Both splits use the same eight tokens. The model starts at zero logits and trains at learning rate 0.6 with L2 off.</p></details>';
  const guided = !!courseRoute(location.hash);
  if (guided) {
    const settings = c.querySelector('details');
    settings.querySelector('summary').textContent = 'Optional · Explore training and prediction details';
    settings.append($('ckOne'), $('ckReset'), c.querySelector('label[for="ckRef"]'), $('ckRef'));
    $('ckBest').textContent = 'Check against the lowest loss';
  }
  function renderFrame(){
    const run=checkpointRun, m=run.model, e=run.selected, f=run.frames[e], best=run.frames[run.best];
    const reference={best:run.best,latest:m.epoch,initial:0,kept:run.kept}[$('ckRef').value]??0;
    const ref=run.frames[reference];
    $('ckEpoch').max=String(m.epoch);$('ckEpoch').value=String(e);$('ckEpoch').disabled=m.epoch===0;
    $('ckEpochNumber').textContent=e+' of '+m.epoch;
    $('ckOne').disabled=$('ckTrain').disabled=m.epoch===200;
    $('ckRef').querySelector('[value=kept]').disabled=run.kept===null;
    $('ckStatus').textContent='Lowest validation loss so far: '+best.validation.toFixed(3)+' nats at epoch '+run.best+'.'+(run.kept===null?'':' Your kept checkpoint: epoch '+run.kept+'.')+(m.epoch===200?' Reached the 200-epoch limit.':'');
    const rows=m.valid.map(([input,target])=>{
      const p=distribution(f.scores[input])[target], baseline=distribution(ref.scores[input])[target];
      const delta=100*(p-baseline);
      return '<tr><th scope="row">'+esc(m.vocab[input])+' → '+esc(m.vocab[target])+'</th><td>'+(baseline*100).toFixed(2)+'%</td><td>'+(p*100).toFixed(2)+'%</td><td>'+(Math.abs(delta)<.005?'Even':(delta>0?'Better +':'Worse −')+Math.abs(delta).toFixed(2)+' pp')+'</td></tr>';
    }).join('');
    out.innerHTML='<p class="meta">INSPECTING EPOCH '+e+'</p>'+checkpointChart(run)+
      '<p class="curvekey">━━ Training '+f.training.toFixed(3)+' &nbsp; ┄┄ Validation '+f.validation.toFixed(3)+'</p>'+
      '<p class="note">'+(e>run.best&&f.validation>best.validation&&f.training<best.training?'Since epoch '+run.best+', training loss has fallen while validation loss has risen. The model has grown more certain about continuations in the training sentences.':m.epoch===0?'Train to record the first checkpoints.':'Scrub the epoch slider to inspect the recorded weights. Training resumes from the latest epoch.')+'</p>'+
      '<h3>Validation predictions</h3><p class="note">Each row shows the probability of the observed next token. A higher probability means less loss on that pair.</p>'+
      '<div class="dataDistribution" tabindex="0" aria-label="Validation target probability changes"><table class="compare"><thead><tr><th>Pair</th><th>Reference<br>epoch '+reference+'</th><th>Inspected<br>epoch '+e+'</th><th>Change</th></tr></thead><tbody>'+rows+'</tbody></table></div>';
    if (guided) {
      $('ckBest').hidden = run.kept === null;
      $('ckKeep').disabled = m.epoch === 0;
      $('ckStatus').textContent = run.kept === null ? '' : 'Your choice: epoch '+run.kept+'.';
      out.innerHTML = '<p class="meta">INSPECTING EPOCH '+e+'</p><p class="generated">Loss on fresh sentences: '+f.validation.toFixed(3)+'</p><p class="note">Latest epoch '+m.epoch+': '+run.frames[m.epoch].validation.toFixed(3)+'. Lower is better.</p><details><summary>Optional · Inspect the curves and predictions</summary>'+out.innerHTML+'</details>';
    }
  }
  $('ckTrain').onclick=()=>{extendCheckpoints(checkpointRun,40);renderFrame()};
  $('ckOne').onclick=()=>{extendCheckpoints(checkpointRun,1);renderFrame()};
  $('ckEpoch').oninput=e=>{checkpointRun.selected=+e.target.value;renderFrame()};
  $('ckBest').onclick=()=>{checkpointRun.selected=checkpointRun.best;renderFrame()};
  $('ckKeep').onclick=()=>{checkpointRun.kept=checkpointRun.selected;renderFrame()};
  $('ckReset').onclick=()=>{checkpointRun=newCheckpointRun();$('ckRef').value='best';renderFrame()};
  $('ckRef').onchange=renderFrame;
  renderFrame();
}
