// Both explainers work on copies and use the same one-example update as the bench.
function attachFundamentals(footer, slug) {
  const matrix = slug === 'training-step';
  const name = matrix ? 'matrix' : 'stochastic-gradient';
  const box = document.createElement('details');
  box.className = 'visualFundamentals';
  box.innerHTML = '<summary>Visual fundamentals · ' +
    (matrix ? 'Where did that weight change?' : 'What if we draw just one example?') + '</summary>';
  footer.querySelector('.pathConcept').after(box);
  const open = () => {
    if (!box.open || box.dataset.ready) return;
    box.dataset.ready = 'true';
    if (matrix) buildMatrix(box);
    else buildGradientCards(box);
    const link = document.createElement('a');
    link.href = pathHref(slug, name);
    link.textContent = 'Link to this explainer';
    box.append(link);
  };
  box.addEventListener('toggle', open);
  if (location.hash === pathHref(slug, name)) {
    box.open = true;
    open();
    requestAnimationFrame(() => box.scrollIntoView({block:'start'}));
  }
}

function buildMatrix(box) {
  const example = model.train.length ? model : makeModel(seed);
  const baseline = example.logits.map(row => row.slice());
  let scores = baseline.map(row => row.slice());
  const pairs = [...new Map(example.train.map(pair => [pair.join(','), pair])).values()];
  box.insertAdjacentHTML('beforeend','<p>Each row starts with a word. Read across it to see the scores for what might come next. Choose a pair, predict which cell will rise, then update this copy.</p>' +
    (example !== model ? '<p>Your corpus has no pairs yet. This view uses the example corpus.</p>' : '') +
    '<label>Training pair <select></select></label><div class="matrixScroll" tabindex="0" aria-label="Scrollable score matrix"></div>' +
    '<button class="btn" type="button">Update once</button> <button class="btn secondary" type="button">Restore starting scores</button><p role="status"></p>' +
    '<p>A <strong>matrix</strong> is a rectangular arrangement of numbers. Here each cell holds a learned score for one possible continuation. In transformer layers, rows and columns often represent features, and a matrix combines them into new representations.</p>');
  const select = box.querySelector('select');
  pairs.forEach(([a,b],i) => select.add(new Option(example.vocab[a]+' → '+example.vocab[b],i)));
  select.selectedIndex = Math.max(0,pairs.findIndex(([a,b]) => example.vocab[a]==='moon' && example.vocab[b]==='rises'));
  function paint() {
    const [input,target] = pairs[select.selectedIndex];
    const head = example.vocab.map(w=>'<th scope="col">'+esc(w)+'</th>').join('');
    const rows = scores.map((row,i)=>'<tr class="'+(i===input?'matrixRow':'')+'"><th scope="row">'+esc(example.vocab[i])+'</th>'+
      row.map((value,j)=>'<td class="'+(i===input && j===target?'matrixTarget':'')+'">'+value.toFixed(2)+'</td>').join('')+'</tr>').join('');
    box.querySelector('.matrixScroll').innerHTML='<table><caption>Raw scores · selected row and target cell highlighted</caption><thead><tr><th>Input / next</th>'+head+'</tr></thead><tbody>'+rows+'</tbody></table>';
  }
  const [update,reset] = box.querySelectorAll('button');
  const status = box.querySelector('[role=status]');
  update.onclick = () => {
    const [input,target] = pairs[select.selectedIndex];
    const old = scores[input][target];
    scores[input] = onePairUpdate(scores[input],target,.6).afterScores;
    paint();
    status.textContent = select.selectedOptions[0].text+' changed from '+old.toFixed(2)+' to '+scores[input][target].toFixed(2)+'. '+(example.vocab.length>1?'The other scores in this row fell. Other rows stayed fixed.':'With one possible token its chance is already 100%, so the score stays fixed.');
  };
  reset.onclick = () => { scores=baseline.map(row=>row.slice()); paint(); status.textContent='Starting scores restored.'; };
  select.onchange = () => { paint(); status.textContent=''; };
  paint();
}

function buildGradientCards(box) {
  const vocab = makeModel(seed).vocab;
  const rises = vocab.indexOf('rises'), glows = vocab.indexOf('glows');
  let row = vocab.map(()=>0), selection = null;
  box.insertAdjacentHTML('beforeend','<p>Watch one score: <strong>moon → rises</strong>. Two training cards share the clue “moon” but give different answers. Each arrow shows how one update would move that score at the current weights.</p>'+
    '<div class="pushCards"></div><button class="btn" type="button">Draw one example</button> <button class="btn secondary" type="button">Use both examples</button> '+
    '<button class="btn" type="button">Apply update</button> <button class="btn secondary" type="button">Reset</button><p role="status"></p>'+
    '<p>A <strong>gradient</strong> describes how loss responds to a small weight change. The arrows point in the direction that reduces loss. Drawing a random training example gives a <strong>stochastic gradient</strong>, an estimate of the full-set gradient. Using both cards averages their signals. Draw again before applying: the same card gives the same push at the same weights.</p>');
  const [draw,both,apply,reset] = box.querySelectorAll('button');
  const status = box.querySelector('[role=status]');
  function shifts() {
    return [rises,glows].map(target => onePairUpdate(row,target,.6).afterScores.map((v,i)=>v-row[i]));
  }
  function delta(i, signals) {
    return selection===2 ? (signals[0][i]+signals[1][i])/2 : signals[selection][i];
  }
  function arrow(value) {return (value>=0?'↑ +':'↓ −')+Math.abs(value).toFixed(3);}
  function paint() {
    const signals = shifts();
    box.querySelector('.pushCards').innerHTML=signals.map((signal,i)=>'<div class="pushCard '+(selection===2||selection===i?'chosen':'')+'"><span>The moon '+(i?'glows':'rises')+'</span><strong>'+arrow(signal[rises])+'</strong><small>Proposed score change</small></div>').join('');
    apply.disabled=selection===null;
    return signals;
  }
  function choose(i) {
    selection=i;
    const signals=paint();
    status.textContent=(i===2?'Both cards, averaged':i===0?'Drew “the moon rises”':'Drew “the moon glows”')+'. Proposed change: '+arrow(delta(rises,signals))+'. Current score: '+row[rises].toFixed(3)+'.';
  }
  draw.onclick=()=>choose(Math.random()<.5?0:1);
  both.onclick=()=>choose(2);
  apply.onclick=()=>{
    const old=row[rises], signals=shifts();
    row=row.map((v,i)=>v+delta(i,signals)); selection=null; paint();
    status.textContent='Applied. The score moved from '+old.toFixed(3)+' to '+row[rises].toFixed(3)+'. The arrows now show the next possible updates.';
  };
  reset.onclick=()=>{row.fill(0);selection=null;paint();status.textContent='Starting score: 0.000.';};
  reset.onclick();
}
