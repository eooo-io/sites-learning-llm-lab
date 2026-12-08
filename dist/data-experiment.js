// Build both arms from the union vocabulary, even at zero copies.
function compareCorpora(base, extra, copies, epochs) {
  const vocabulary = [...new Set([...tokenize(base), ...tokenize(extra)])];
  const a = makeModel(base, vocabulary);
  const b = makeModel([base, ...Array(copies).fill(extra)].join('\n'), vocabulary);
  for (let i=0; i<epochs; i++) {
    update(a, 0);
    update(b, 0);
  }
  return {a,b};
}

function setupDataExperiment() {
  const controls=$('controls'), result=$('result');
  controls.innerHTML='<label for="baseText">Original corpus · both models</label><textarea id="baseText" maxlength="400" rows="4"></textarea>'+
    '<label for="extraText">Counterexample · model B only</label><input type="text" maxlength="120" id="extraText" value="the moon glows">'+
    '<label for="copies">Copies of counterexample · <output id="copyCount">1</output></label><input id="copies" type="range" min="0" max="20" value="1">'+
    '<label for="sharedEpoch">Training epochs · <output id="epochCount">25</output></label><input id="sharedEpoch" type="range" min="0" max="60" value="25">'+
    '<label for="dataPrompt">Compare predictions after</label><select id="dataPrompt"></select>'+
    '<details><summary>Evaluation text and training settings</summary><label for="evalText">Shared evaluation text · one sentence per line</label><textarea id="evalText" maxlength="400" rows="2">the moon glows\nthe sun rises</textarea><p>Both runs start with zero logits and the same vocabulary. Each epoch uses one full-batch update per observed input row at learning rate 0.6 and L2 strength 0. Moving a slider reruns both models from the start.</p></details>';
  const guided = !!courseRoute(location.hash);
  $('baseText').value=corpus;
  if (guided) {
    $('copies').value = 0;
    const settings = controls.querySelector('details');
    settings.querySelector('summary').textContent = 'Optional · Change the text and training settings';
    for (const id of ['baseText','extraText','sharedEpoch','dataPrompt']) {
      settings.append(controls.querySelector('label[for="'+id+'"]'), $(id));
    }
  }
  let trained, lastSettings, prompt='moon';
  function renderComparison(){
    const base=$('baseText').value, extra=$('extraText').value;
    const copies=Number($('copies').value), epochs=Number($('sharedEpoch').value);
    $('copyCount').textContent=copies;
    $('epochCount').textContent=epochs;
    const settings=JSON.stringify([base,extra,copies,epochs]);
    if(settings!==lastSettings){
      trained=compareCorpora(base,extra,copies,epochs);
      lastSettings=settings;
      const vocab=trained.a.vocab;
      if(!vocab.includes(prompt))prompt=vocab[0]||'';
      $('dataPrompt').innerHTML=vocab.map(t=>'<option>'+esc(t)+'</option>').join('');
      $('dataPrompt').value=prompt;
    }
    const {a,b}=trained;
    if(!a.train.length){result.textContent='Add at least two tokens on one line of the original corpus to compare the runs.';return}
    if(copies && tokenize(extra).length<2){result.textContent='Enter at least two tokens in the counterexample, or set its copies to zero.';return}
    const input=a.ids.get(prompt);
    const pa=distribution(a.logits[input]),pb=distribution(b.logits[input]);
    const pct=n=>(100*n).toFixed(1)+'%';
    const pp=n=>(n>0?'+':'')+(100*n).toFixed(1);
    const words=a.vocab.map((t,i)=>({t,i})).sort((x,y)=>Math.max(pa[y.i],pb[y.i])-Math.max(pa[x.i],pb[x.i]));
    const header='<tr><th>Next token</th><th>A · original</th><th>B · edited</th><th>Δ pp</th></tr>';
    const rows=words.map(({t,i})=>'<tr><th>'+esc(t)+'</th><td>'+pct(pa[i])+'</td><td>'+pct(pb[i])+'</td><td>'+pp(pb[i]-pa[i])+'</td></tr>').join('');
    const evalLines=$('evalText').value.split('\n').map(tokenize).filter(line=>line.length>1);
    const evalPairs=pairs(evalLines.map(line=>line.map(w=>a.ids.get(w))));
    const known=evalPairs.filter(p=>p.every(id=>id!==undefined));
    const originalLines=new Set(base.split('\n').map(t=>JSON.stringify(tokenize(t))));
    const extraLine=JSON.stringify(tokenize(extra));
    const overlapA=evalLines.filter(line=>originalLines.has(JSON.stringify(line))).length;
    const overlapB=evalLines.filter(line=>originalLines.has(JSON.stringify(line))||(copies>0&&JSON.stringify(line)===extraLine)).length;
    const loss=m=>known.length?measure(m,known).toFixed(3):'N/A';
    result.innerHTML='<p class="meta">EPOCH '+epochs+' · '+a.vocab.length+' SHARED TOKENS</p><p class="generated">After “'+esc(prompt)+'”</p>'+
      '<p class="note">A learned from '+a.train.length+' token pairs. B learned from '+b.train.length+'. The last column shows B minus A in percentage points.</p>'+
      '<div class="dataDistribution" tabindex="0" aria-label="Next-token probabilities"><table class="compare"><thead>'+header+'</thead><tbody>'+rows+'</tbody></table></div>'+
      '<h3>Same evaluation text</h3><table class="compare"><thead><tr><th>Measure</th><th>A</th><th>B</th></tr></thead><tbody><tr><th>Loss (nats)</th><td>'+loss(a)+'</td><td>'+loss(b)+'</td></tr><tr><th>Training sentences in evaluation¹</th><td>'+overlapA+'</td><td>'+overlapB+'</td></tr></tbody></table>'+
      '<p class="note">Scored '+known.length+' of '+evalPairs.length+' evaluation pairs with known tokens. Lower loss means more probability on the supplied targets.</p><p class="note">¹ Of '+evalLines.length+' evaluation sentences, this many also occur in each training corpus.'+(overlapA||overlapB?' The loss includes those familiar examples.':'')+'</p>';
    if (guided) {
      const details = document.createElement('details');
      details.innerHTML = '<summary>Optional · Compare evaluation results</summary>';
      const start = result.querySelector('h3');
      while (start.nextSibling) details.append(start.nextSibling);
      start.replaceWith(details);
    }
  }
  for(const id of ['baseText','extraText','copies','sharedEpoch','evalText'])$(id).oninput=renderComparison;
  $('dataPrompt').onchange=e=>{prompt=e.target.value;renderComparison()};
  renderComparison();
}
