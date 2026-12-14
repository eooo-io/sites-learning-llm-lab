const layerState={stage:0,key:null,data:null};
const layerNames=['Input embedding','Self-attention','Feed-forward','Self-attention','Feed-forward','Next-token forecast'];
function layerLabel(i){return i>0&&i<5?'Block '+(i<=2?'1':'2')+' · '+layerNames[i]:layerNames[i]}
function layerBars(s) {
  const cols=s.kind==='input'?['Token','Position','Input state']:s.kind==='output'?['Final state','Normalized']:['Incoming','Update','After addition'];
  const vectors=s.update?[s.before,s.update,s.after]:[s.before,s.after];
  const max=Math.max(.00001,...vectors.flat().map(Math.abs));
  return '<div class="coordinateTable"><table><thead><tr><th>Dim.</th>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+
    s.after.map((_,i)=>'<tr><th scope="row">'+(i+1)+'</th>'+vectors.map(v=>{const x=v[i],w=48*Math.abs(x)/max;
      return '<td><span>'+fixed(x)+'</span><i aria-hidden="true" style="--start:'+(x<0?50-w:50)+'%;--width:'+w+'%"></i></td>';
    }).join('')+'</tr>').join('')+'</tbody></table></div>';
}
function layerDetail(s,tokens) {
  if(s.kind==='input')return '<p>The input combines the learned word vector with a position signal. Compare Original and Edited at the same final word: its input embedding stays identical even when an earlier word changes.</p>';
  if(s.kind==='attention')return '<p>Two heads read the normalized states of visible positions. Each forms its own weighted mixture. Their concatenated outputs are projected into an eight-number update and added to the incoming state.</p>'+
    '<details open><summary>Where each head attends</summary>'+numericTable(['Visible position','Head 1','Head 2'],tokens.map((t,i)=>[(i+1)+' · '+esc(t),...(s.weights.map(w=>(w[i]*100).toFixed(1)+'%'))]))+'</details>';
  if(s.kind==='ffn')return '<p>At this position, the network normalizes the state, expands eight coordinates to sixteen, and applies ReLU, which sets negative activations to zero. It projects those features back to eight coordinates and adds the update.</p><details><summary>Inspect the 16 activated features</summary>'+vector('After ReLU',s.features)+'</details>';
  return '<p>The decoder normalizes the last hidden state, projects it to one logit per candidate token, and applies softmax. This is the model’s actual next-token distribution.</p>';
}
function drawDecoder(tokens,edited){
  const panel=$('decoderLab');
  const key=JSON.stringify(tokens);
  if(key!==layerState.key){layerState.data=runDecoder(tokens);layerState.key=key}
  const index=layerState.stage, s=layerState.data[index], isOutput=s.kind==='output';
  const scores=isOutput?s.logits:project(rms(s.after),decoderWeights.readout);
  const probabilities=distribution(scores);
  const rankings=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]);
  const unknown=tokens.filter(t=>!decoderWeights.vocab.includes(t));
  function stepButton(i){return '<button type="button" id="layerStep'+i+'" aria-current="'+(i===index?'step':'false')+'">'+layerNames[i]+'</button>'}
  panel.innerHTML='<div class="decoderhead"><span class="eyebrow">TRAINED DECODER · 2 BLOCKS / 2 HEADS</span><h3 id="decoderTitle" tabindex="-1">Follow a word through the layers</h3><p>This second model learned from the same 48 animal sentences. Each position carries an eight-number state. Follow the selected position and compare the update written by each operation.</p></div>'+
    '<div class="traceSelectors"><div><label for="decoderWord">Word to follow</label><select id="decoderWord">'+tokenize(attentionDemo.sentence).map((w,i)=>'<option value="'+i+'">'+(i+1)+' · '+esc(edited&&attentionDemo.selected>0&&i===attentionDemo.edit?tokenize(attentionDemo.replacement)[0]:w)+'</option>').join('')+'</select></div><div><label for="decoderRun">Sentence version</label><select id="decoderRun"><option value="original">Original</option><option value="edited">Edited</option></select></div></div>'+
    '<p class="decoderPrefix">Visible prefix · <b>'+tokens.map(esc).join(' ')+'</b></p>'+
    (unknown.length?'<p>Unfamiliar tokens use the shared zero word embedding: '+[...new Set(unknown)].map(esc).join(', ')+'.</p>':'')+
    '<div class="decoderGrid"><div class="decoderMap" role="group" aria-label="Decoder computation path"><div><small>INPUT</small>'+stepButton(0)+'</div>'+
    [1,2].map((n)=>'<div><small>HIDDEN BLOCK '+n+'</small>'+stepButton(2*n-1)+stepButton(2*n)+'</div>').join('')+
    '<div><small>OUTPUT</small>'+stepButton(5)+'</div></div>'+
    '<div class="decoderInspect"><p class="eyebrow">POSITION '+tokens.length+' · '+esc(tokens.at(-1))+'</p><h4>'+layerLabel(index)+'</h4>'+layerDetail(s,tokens)+layerBars(s)+
    '<p class="rounding">Bars share one scale within this step. Left of center is negative. Values are rounded to three decimals.</p></div></div>'+
    '<div class="readout"><h4>'+(isOutput?'Final prediction':'Intermediate forecast probe')+'</h4>'+
    (isOutput?'':'<p>What would this state predict if the decoder stopped here? This probe applies the final normalization and output weights early. The model continues through the remaining stages.</p>')+
    numericTable(['Candidate','Logit','Probability'],rankings.slice(0,5).map(i=>[esc(decoderWeights.vocab[i+1]),fixed(scores[i]),(100*probabilities[i]).toFixed(2)+'%']))+'</div>'+
    '<div class="tracePager"><button class="btn secondary" id="layerBack" '+(index===0?'disabled':'')+'>Previous stage</button><button class="btn" id="layerNext" '+(isOutput?'disabled':'')+'>Next stage</button></div>';
  $('decoderWord').value=String(attentionDemo.selected);$('decoderRun').value=edited?'edited':'original';
  $('decoderWord').onchange=e=>{attentionDemo.selected=+e.target.value;syncAttention();$('decoderWord').focus({preventScroll:true})};
  $('decoderRun').onchange=e=>{traceState.edited=e.target.value==='edited';attentionOutput();$('decoderRun').focus({preventScroll:true})};
  const move=i=>{layerState.stage=i;drawDecoder(tokens,edited);$('layerStep'+i).focus({preventScroll:true})};
  layerNames.forEach((_,i)=>$('layerStep'+i).onclick=()=>move(i));
  $('layerBack').onclick=()=>move(index-1);$('layerNext').onclick=()=>move(index+1);
}

// A cuboid's XY face is its footprint, with its other faces folded into depth.
function contextSolid(tag, attributes, contents) {
  const sides=['back','north','south','west','east'].map(side=>'<i aria-hidden="true" class="ctxFace '+side+'"></i>').join('');
  return '<'+tag+' '+attributes+'>'+sides+'<span class="ctxFront">'+contents+'</span></'+tag+'>';
}

function attachContextOrbit(host, camera, initial) {
  const scene=host.querySelector('.ctxOrbit');
  if(!scene) return;
  const model=scene.querySelector('.ctxWorld');
  const limits=(value,low,high)=>Math.min(high,Math.max(low,value));
  function position(yaw,pitch) {
    camera.yaw=((yaw%360)+360)%360;
    camera.pitch=limits(pitch,-60,60);
    model.style.setProperty('--yaw',camera.yaw+'deg');
    model.style.setProperty('--pitch',camera.pitch+'deg');
  }
  position(camera.yaw,camera.pitch);
  function turn(direction) {
    if(direction==='reset') position(initial.yaw,initial.pitch);
    else if(direction==='up'||direction==='down') position(camera.yaw,camera.pitch+(direction==='up'?-12:12));
    else position(camera.yaw+(direction==='left'?-20:20),camera.pitch);
  }
  host.querySelectorAll('[data-orbit]').forEach(button=>button.onclick=()=>turn(button.dataset.orbit));
  const keys={ArrowLeft:'left',ArrowRight:'right',ArrowUp:'up',ArrowDown:'down',Home:'reset'};
  scene.onkeydown=event=>{
    if(keys[event.key]) { event.preventDefault();turn(keys[event.key]); }
  };
  let start=null,dragged=false;
  scene.onpointerdown=event=>{
    if(!event.isPrimary||event.button!==0) return;
    start={id:event.pointerId,x:event.clientX,y:event.clientY,yaw:camera.yaw,pitch:camera.pitch};
    dragged=false;
  };
  scene.onpointermove=event=>{
    if(!start||event.pointerId!==start.id) return;
    const dx=event.clientX-start.x,dy=event.clientY-start.y;
    if(!dragged && Math.hypot(dx,dy)<5) return;
    if(!dragged) scene.setPointerCapture(event.pointerId);
    dragged=true;position(start.yaw+dx*.7,start.pitch-dy*.5);
  };
  scene.onpointerup=scene.onpointercancel=()=>{start=null;};
  scene.onpointerleave=()=>{if(!dragged) start=null;};
  scene.addEventListener('click',event=>{
    if(dragged && event.detail!==0){ event.preventDefault();event.stopPropagation(); }
  },true);
}

// Compare both sequences with identical weights at the same causal position.
function renderContextComparison(host) {
  const c = contextRoute, state = c.read();
  const names = c.stages, labels = [...names, 'No difference at this position'];
  const hardware = [
    ['High-bandwidth memory', 'Holds the model’s embedding and weight tables. A kernel can load the rows or tiles needed for this operation.'],
    ['On-chip storage', 'Registers and shared memory keep small tiles of weights and activations close to the units that use them.'],
    ['Matrix units', 'On a GPU with tensor cores, suitably batched projections can multiply tiles of activations and weights together. An embedding lookup only reads a row.'],
    ['Arithmetic units', 'Scalar and vector instructions perform additions, reductions and nonlinear operations such as ReLU, depending on the kernel.']
  ];
  const mappings = [
    ['read embedding row', 'hold the selected row', 'no matrix multiply for lookup', 'add position signal'],
    ['load projection weights', 'hold queries, keys and values', 'project and mix visible values', 'scale, normalize and add residual'],
    ['load feed-forward weights', 'hold intermediate features', 'expand and project features', 'apply ReLU and add residual'],
    ['load projection weights', 'hold updated queries, keys and values', 'project and mix contextual values', 'scale, normalize and add residual'],
    ['load feed-forward weights', 'hold intermediate features', 'expand and project features', 'apply ReLU and add residual'],
    ['load vocabulary weights', 'hold the final state', 'project to candidate scores', 'normalize and apply softmax']
  ];
  const defaults={assembly:{yaw:-22,pitch:-9},gpu:{yaw:-17,pitch:32}};
  const cameras={assembly:{...defaults.assembly},gpu:{...defaults.gpu}};
  function orbit(model, name) {
    return '<div class="ctxOrbit '+name+'" tabindex="0" role="group" aria-label="Rotatable '+(name==='gpu'?'GPU package':'decoder assembly')+'"><div class="ctxWorld">'+model+'</div></div>'+
      '<div class="ctxOrbitTools" role="group" aria-label="Camera controls">'+[['left','←','Rotate left'],['right','→','Rotate right'],['up','↑','Tilt up'],['down','↓','Tilt down'],['reset','Reset','Reset view']].map(([key,text,label])=>'<button data-orbit="'+key+'" title="'+label+'" aria-label="'+label+'">'+text+'</button>').join('')+'</div><p class="ctxCaption">Drag to orbit, or use the arrow keys. Home resets the view.</p>';
  }
  function paint(focus) {
    const pos = state.pos, stage = state.stage;
    const runs = ['dog','cat'].map(animal => runDecoder(c.tokens(animal).slice(0,pos+1)));
    const values = (run,i) => i === 5 ? run[i].logits : run[i].after;
    const diff = (i) => values(runs[0],i).map((v,j) => Math.abs(v-values(runs[1],i)[j]));
    const first = names.findIndex((_,i) => diff(i).some(x => x > 1e-10));
    const maxDiff = Math.max(...diff(stage)), revealed = state.guess !== null || state.view !== 'lab';
    const word = pos === 1 ? 'dog / cat' : c.tokens('dog')[pos];
    const rows = ['dog','cat'].map((a,r) => '<div class="ctxSentence"><strong>Run '+(r+1)+'</strong><div>'+c.tokens(a).map((t,i) => '<button data-pos="'+i+'" data-run="'+a+'" aria-label="Run '+(r+1)+', position '+(i+1)+', '+t+'" aria-pressed="'+(i===pos)+'" class="'+(i===1?'swap ':'')+(i>pos?'future':'')+'">'+t+'</button>').join(' ')+'</div></div>').join('');
    let body;
    if(!revealed) {
      body = '<h3>Where will the two runs first differ at “'+word+'”?</h3><p>Choose an operation, then test your prediction by stepping through both runs.</p><form id="ctxPredict"><label for="ctxGuess">Your prediction</label><select required id="ctxGuess"><option value="">Choose a stage</option>'+labels.map((n,i)=>'<option value="'+i+'">'+n+'</option>').join('')+'</select><button class="btn">Test my prediction</button></form>';
    } else {
      const knownFirst = first >= 0 && stage >= first;
      const feedback = knownFirst ? 'First difference · '+names[first]+'. '+(first===0?'The selected animal has its own learned embedding.':'At this position, attention mixes information from the earlier animal into the state.') :
        stage === 5 ? 'Both runs match throughout. The animal is later than the selected position, so it is outside the visible prefix.' : 'The two runs still match at this position.';
      const feedbackMarkup = '<p class="ctxFeedback" role="status">'+feedback+'</p>';
      const operation = [
        'Add the word’s learned embedding and its position signal.',
        'Two heads mix values from visible words. The block projects the mixture and adds it to the incoming state.',
        'Expand each state into sixteen features, apply ReLU and project the update back to eight dimensions.',
        'The next two heads mix states that already contain context from block 1.',
        'A second position-wise network transforms each state and adds another update.',
        'Normalize the last state and score the vocabulary. Softmax turns those scores into next-word probabilities.'
      ][stage];
      const vectors = runs.map(run => values(run,stage));
      const max = Math.max(0.00001,...vectors.flat().map(Math.abs));
      const scale = v => Math.round(1000 * Math.abs(v)/max)/10;
      const chart = stage===5 ? ['barks','purrs'].map(w=>{
        const i=decoderWeights.vocab.indexOf(w)-1;
        return '<div class="ctxForecast"><strong>'+w+'</strong>'+vectors.map((v,r)=>{const p=distribution(v)[i]*100;return '<div>Run '+(r+1)+' · '+p.toFixed(2)+'%<meter min="0" max="100" value="'+p+'"></meter></div>'}).join('')+'</div>';
      }).join('') : '<div class="ctxVectors" role="img" aria-label="Eight coordinates for the two runs. Maximum absolute difference '+maxDiff.toFixed(4)+'.">'+vectors.map((v,r)=>'<div><b>Run '+(r+1)+'</b>'+v.map(x=>'<i style="--pct:'+(scale(x)/2)+'%;--start:'+(x<0?50-scale(x)/2:50)+'%" title="'+x.toFixed(4)+'"></i>').join('')+'</div>').join('')+'</div><small>Eight coordinates on a shared scale. Bars extend left for negative values and right for positive values.</small>';
      const vals = '<details class="ctxValues"><summary>Inspect numeric readouts</summary>'+numericTable([stage===5?'Candidate':'Coordinate','Run 1','Run 2','Absolute difference'],vectors[0].map((v,i)=>[stage===5?esc(decoderWeights.vocab[i+1]):i+1,v.toFixed(5),vectors[1][i].toFixed(5),diff(stage)[i].toFixed(5)]))+'</details>';
      const nav = '<nav class="ctxViewNav" aria-label="View this computation">'+[['lab','Comparison'],['assembly','3D assembly'],['gpu','GPU hardware']].map(([key,title])=>'<button data-view="'+key+'" aria-pressed="'+(key===state.view)+'">'+title+'</button>').join('')+'</nav>';
      const stages = names.map((n,i)=>'<button data-stage="'+i+'" aria-current="'+(i===stage?'step':'false')+'">'+n+(knownFirst && i===first?'<span data-presentation-result> · first difference</span>':'')+'</button>');
      const stagePlates = names.map((name,i)=>contextSolid('button','class="ctxSolid ctxLayer" data-stage="'+i+'" style="--row:'+i+'" aria-label="'+name+'" aria-current="'+(stage===i?'step':'false')+'"',name));
      const assembly = orbit('<div class="ctxStack">'+stagePlates.join('')+'</div>','assembly')+'<p>Signal flows from the bottom up. Select a layer to compare its output.</p>';
      const external = '<a class="ctxLink" href="'+c.url(state,'observatory','https://transformer.eoooio.chatgpt.site/')+'">Open full Transformer Observatory ↗</a>';
      const chipNames=['HBM','On-chip storage','Matrix units','Arithmetic units'];
      function chip(i) { return contextSolid('button','class="ctxSolid ctxChip chip'+i+'" data-chip="'+i+'" aria-label="Inspect '+hardware[i][0]+'" aria-pressed="'+(state.chip===i)+'"',chipNames[i]); }
      const memoryStack=[0,1,2].map(i=>contextSolid('div','class="ctxSolid ctxHBMSlice" style="--slice:'+i+'" aria-hidden="true"','')).join('');
      const gpuModel='<div class="ctxBoard">'+contextSolid('div','class="ctxSolid ctxSubstrate"','<b>PACKAGE</b>')+
        contextSolid('div','class="ctxSolid ctxProcessor"','<b>PROCESSOR DIE</b>')+memoryStack+[0,1,2,3].map(chip).join('')+'</div>';
      const chipKey='<div class="ctxChipKey" role="group" aria-label="Inspect GPU component">'+chipNames.map((name,i)=>'<button data-chip="'+i+'" aria-pressed="'+(state.chip===i)+'">'+name+'</button>').join('')+'</div>';
      const gpu = orbit(gpuModel,'gpu')+chipKey+'<p><strong>'+hardware[state.chip][0]+' · '+mappings[stage][state.chip]+'.</strong> '+hardware[state.chip][1]+'</p><p class="ctxCaption">Conceptual GPU mapping. The miniature decoder runs in your browser. Actual placement and fusion depend on the GPU and kernel.</p>';
      body = nav+'<div class="ctxLabGrid"><div>'+(state.view==='assembly'?assembly+external:state.view==='gpu'?gpu+external:'<nav class="ctxStages" aria-label="Computation stages">'+stages.join('')+'</nav>')+'</div><section class="ctxRead" data-presentation-result><span class="eyebrow">POSITION '+(pos+1)+' · '+word+'</span><h3>'+names[stage]+'</h3><p>'+operation+'</p>'+chart+feedbackMarkup+vals+'</section></div>'+
        '<div class="ctxPager"><button id="ctxPrev" '+(stage===0?'disabled':'')+'>Previous stage</button><button class="btn" id="ctxNext" '+(stage===5?'disabled':'')+'>Next stage</button></div><p>'+(state.guess===null?'You can make a prediction for this position.':'Your prediction · '+labels[state.guess]+'.')+' <span data-presentation-result>'+(state.guess!==null && (knownFirst || stage===5) ? ((first<0?6:first)===state.guess?'Your prediction matches the computation.':(first<0?'The states match at every stage.':'The states first differ at '+names[first]+'.')):'')+'</span> <button id="ctxRetry">Predict again</button></p>';
    }
    host.hidden=false;
    host.setAttribute('aria-labelledby','traceTitle');
    host.innerHTML='<div class="ctxExperiment"><p class="eyebrow">PAIRED DECODER RUNS</p><h2 id="traceTitle" tabindex="-1">Where does the animal change the forecast?</h2><p>Select the same position in both sentences. Words after it are outside its causal window.</p><div class="ctxPins">'+rows+'</div>'+body+'</div>';
    const on=(selector,fn)=>host.querySelectorAll(selector).forEach(el=>el.onclick=()=>fn(el));
    function save(target) {
      try { history.replaceState(history.state,'',c.url(state,state.view)); } catch { /* The current comparison still works inside a history-restricted embed. */ }
      paint(target);
    }
    function step(i) { state.stage=i;state.component=c.components[i];save('[data-stage="'+i+'"], #ctxNext:not(:disabled), #ctxPrev'); }
    on('[data-pos]',el=>{const i=+el.dataset.pos;state.animal=el.dataset.run;if(i!==state.pos){state.pos=i;state.stage=0;state.component=c.components[0];state.view='lab';state.guess=null;}save('[data-run="'+state.animal+'"][data-pos="'+i+'"]');});
    const form=host.querySelector('#ctxPredict');
    if(form) form.onsubmit=e=>{e.preventDefault();state.guess=+form.querySelector('select').value;state.view='lab';save('[data-stage="0"]');};
    on('[data-stage]',el=>step(+el.dataset.stage));
    on('[data-view]',el=>{state.view=el.dataset.view;save('[data-view="'+state.view+'"]');});
    on('[data-chip]',el=>{state.chip=+el.dataset.chip;save((el.closest('.ctxChipKey')?'.ctxChipKey ':'.ctxBoard ')+'[data-chip="'+state.chip+'"]');});
    if(state.view!=='lab') attachContextOrbit(host,cameras[state.view],defaults[state.view]);
    on('#ctxPrev',()=>step(stage-1));
    on('#ctxNext',()=>step(stage+1));
    on('#ctxRetry',()=>{state.guess=null;state.stage=0;state.component=c.components[0];state.view='lab';save('#ctxGuess');});
    if(focus) host.querySelector(focus)?.focus({preventScroll:true});
  }
  paint();
}

  // A hash-only module link carries the previous query string into its new
  // history entry. Clean that entry while preserving Back to the comparison.
  function clearOutsideLab() {
    const current=new URL(location.href);
    if(current.hash==='#learn/attention/layers' || !['lab','assembly','gpu'].includes(current.searchParams.get('view'))) return;
    for(const key of ['view','pos','stage','component','animal','chip','guess']) current.searchParams.delete(key);
    try { history.replaceState(history.state,'',current.href); } catch { /* Restricted embedded histories can still navigate. */ }
  }
