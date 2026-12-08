function attachJourneyExperiments(footer, slug, lab) {
  const experiments = {
    train: [['Who supplies the next word?', showTwoLanes]],
    generate: [['Compare the training and generation lanes', showTwoLanes]],
    'training-data': [['Can practice loss fall while the answer is wrong?', showAtlas]],
    attention: [['What survives a change of context?', showContextComparison], ['Which words can this position see?', showVisibility]]
  };
  if (lab !== slug) return;
  for (const [title, setup] of experiments[slug] || []) {
    const box = document.createElement('details');
    box.className = 'visualFundamentals';
    const summary = document.createElement('summary');
    summary.textContent = title;
    box.append(summary);
    footer.insertBefore(box, footer.querySelector('.pathReflection'));
    box.addEventListener('toggle', () => {
      if (box.open && !box.dataset.ready) { box.dataset.ready = 'true'; setup(box); }
    });
  }
}
function showTwoLanes(box) {
  box.insertAdjacentHTML('beforeend','<p>Our source sentence is “the moon rises”. Choose a possible first draw for the generation lane. Predict which word each lane will use on its second step.</p><label>First draw to replay <select><option>sun</option><option>moon</option></select></label><button class="btn">Reveal both inputs</button><div class="pushCards" aria-live="polite"></div><p class="laneReason"></p>');
  const pick = box.querySelector('select');
  const paint = reveal => {
    box.querySelector('.pushCards').innerHTML = '<div class="pushCard"><strong>Training</strong><span>the → moon</span><span>Next input: '+(reveal?'moon · from the text':'?')+'</span></div><div class="pushCard"><strong>Generation</strong><span>the → '+pick.value+'</span><span>Next input: '+(reveal?pick.value+' · from the draw':'?')+'</span></div>';
    box.querySelector('.laneReason').textContent = reveal ? 'The text supplies its own targets (self-supervised learning). Training on the actual prefix is teacher forcing. Feeding generated tokens back as context is autoregressive generation.' : '';
  };
  pick.onchange = () => paint(false);
  box.querySelector('button').onclick = () => paint(true);
  paint(false);
}
function showAtlas(box) {
  box.insertAdjacentHTML('beforeend','<p><strong>Fictional atlas entry</strong> · Luma’s capital is Neri.</p><p>The practice book repeatedly prints “Luma Varo”. This two-word format means country followed by capital. Predict what training will do to the chance of the printed answer.</p><button class="btn">Train on the practice book</button> <button class="btn secondary">Check against the atlas</button> <button class="btn secondary">Reset atlas run</button><div aria-live="polite"></div>');
  const [train,check,reset] = box.querySelectorAll('button');
  let atlas, checked;
  function paint() {
    const chances = distribution(atlas.logits[atlas.ids.get('luma')]);
    const best = chances.indexOf(Math.max(...chances));
    box.querySelector('[aria-live]').innerHTML = '<p>Epoch '+atlas.epoch+' · Practice loss '+measure(atlas,atlas.train).toFixed(3)+'</p><p>After “Luma”, chance of “Varo”: <strong>'+(100*chances[atlas.ids.get('varo')]).toFixed(1)+'%</strong>.</p>' +
      (checked ? '<p>'+(!atlas.epoch?'The initial scores are tied.':'The top continuation is '+atlas.vocab[best]+'.')+' The atlas lists Neri. The probability measures how likely a token is under this model. Checking a claim requires evidence about the place.</p>' : '');
  }
  reset.onclick = () => { atlas=makeModel('luma varo\nluma varo',['luma','neri','varo']);checked=false;paint(); };
  train.onclick = () => { for(let i=0;i<20;i++) update(atlas,0); checked=false;paint(); };
  check.onclick = () => { checked=true;paint(); };
  reset.onclick();
}
function showContextComparison(box) {
  const animalPrefix = animal => ['the',animal,'near','the','gate'];
  const barks = head.vocab.indexOf('barks');
  let outputWeights = head.out.map(row=>row.slice()), clues=true, updates=0;
  box.insertAdjacentHTML('beforeend','<p>Both panes use the same attention head. Predict which differences survive clearing the animal clues. Then teach this local copy once and try clearing the clues again.</p><button class="btn">Clear animal clues</button> <button class="btn secondary">Train once on dog → purrs</button> <button class="btn secondary">Restore original weights</button><div class="pushCards" aria-live="polite"></div><p class="weightReadout"></p>');
  const [toggle,train,reset]=box.querySelectorAll('button');
  function paint() {
    toggle.textContent=clues?'Clear animal clues':'Restore animal clues';
    box.querySelector('.pushCards').innerHTML=['dog','cat'].map(animal=>{
      const tokens=clues?animalPrefix(animal):['near','the','gate'];
      const view=attend(tokens,tokens.length-1,outputWeights);
      return '<div class="pushCard"><strong>'+tokens.join(' ')+'</strong><span>Chance of barks: '+(100*view.probs[barks-1]).toFixed(3)+'%</span><span>Attention share at “near”: '+(100*view.weights[tokens.indexOf('near')]).toFixed(3)+'%</span></div>';
    }).join('');
    box.querySelector('.weightReadout').textContent='Shared output weight (feature 1 → barks): '+outputWeights[0][barks].toFixed(5)+' · Training updates: '+updates+'. Clearing the clues gives both panes an identical input. Training changes the shared output weights for future inputs.';
  }
  toggle.onclick=()=>{clues=!clues;paint();};
  train.onclick=()=>{
    const view=attend(animalPrefix('dog'),4,outputWeights);
    const target=head.vocab.indexOf('purrs')-1;
    outputWeights=outputWeights.map((row,j)=>row.map((w,k)=>k===0?w:w-.1*view.mixed[j]*(view.probs[k-1]-Number(k-1===target))));
    updates++;paint();
  };
  reset.onclick=()=>{outputWeights=head.out.map(row=>row.slice());updates=0;paint();};
  paint();
}
function showVisibility(box) {
  box.insertAdjacentHTML('beforeend','<p>Select a position. Predict whether editing a later word will affect its forecast. At “gate”, shorten the window until “dog” drops out.</p><label>Inspect position <select class="inspect"></select></label><label>Word after gate <select class="suffix"><option>behind</option><option>near</option></select></label><label>Window in tokens <input type="range" min="1" max="6" value="6"></label><div class="visibleWords"></div><p aria-live="polite"></p>');
  const inspect=box.querySelector('.inspect'), suffix=box.querySelector('.suffix'), windowSize=box.querySelector('input');
  const words=['the','dog','near','the','gate','behind'];
  words.forEach((w,i)=>inspect.add(new Option((i+1)+' · '+w,i)));
  inspect.value='4';
  function paint() {
    words[5]=suffix.value; inspect.options[5].text='6 · '+suffix.value;
    const pos=Number(inspect.value), width=Number(windowSize.value), first=Math.max(0,pos-width+1);
    const visible=words.slice(first,pos+1), view=attend(visible,visible.length-1);
    box.querySelector('.visibleWords').innerHTML=words.map((w,i)=>{
      const state=i>pos?'future':i<first?'outside window':'visible';
      return '<span class="visibilityToken '+(state==='visible'?'included':'')+'">'+w+'<small>'+(i+1)+' · '+state+'</small></span>';
    }).join('');
    box.querySelector('[aria-live]').textContent='Window: '+width+' tokens. Forecast after “'+words[pos]+'”: barks '+(100*view.probs[head.vocab.indexOf('barks')-1]).toFixed(3)+'%. Position identifies where each word occurs. The causal mask excludes future positions. The window limits how far back this view can reach.';
  }
  inspect.onchange=suffix.onchange=windowSize.oninput=paint;
  paint();
}
