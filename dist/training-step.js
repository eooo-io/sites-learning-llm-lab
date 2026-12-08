// One-example SGD on a copied logit row; the shared trainer keeps its own weights.
function onePairUpdate(scores, target, rate) {
  const before = distribution(scores);
  const gradient = before.map((p, i) => p - Number(i === target));
  const afterScores = scores.map((z, i) => z - rate * gradient[i]);
  const after = distribution(afterScores);
  return {before, gradient, afterScores, after,
    lossBefore: -Math.log(before[target]), lossAfter: -Math.log(after[target])};
}

function setupTrainingStep() {
  const controls = $('controls'), result = $('result');
  const guided = courseRoute(location.hash)?.module.slug === 'training-step';
  if (!model.train.length) {
    controls.innerHTML = '<p>Add two tokens on one line in <a href="#tokenize">Tokenize</a> to create a training pair.</p>';
    result.textContent = 'Waiting for a training pair.';
    return;
  }
  const choices = [...new Map(model.train.map(pair => [pair.join(','), pair])).values()];
  let chosen = Math.max(0,choices.findIndex(([a,b]) => model.vocab[a]==='moon' && model.vocab[b]==='rises'));
  let scores, guesses, revealed, trials;
  const f = n => n.toFixed(3), pct = n => (100*n).toFixed(2)+'%';
  controls.innerHTML = '<label for="sgdPair">Training pair · input → target</label><select id="sgdPair">'+choices.map(([a,b],i)=>'<option value="'+i+'">'+esc(model.vocab[a])+' → '+esc(model.vocab[b])+'</option>').join('')+'</select>'+
    '<label for="sgdRate">Learning rate · <output id="rateLabel">0.60</output></label><input id="sgdRate" type="range" min="0" max="3" step=".05" value=".6">'+
    '<fieldset class="sgdGuesses"><legend>Which scores will move?</legend><p>Predict up, down, or steady for any candidates you want to check.</p><div id="guessRows"></div></fieldset>'+
    button('sgdRun','Update once')+button('sgdReset','Start over',true)+'<p class="hint">Each replay uses a copy of the input token’s scores at epoch '+model.epoch+'. Adjust the slider and replay to compare rates.</p>';
  const rate = () => Number($('sgdRate').value);
  function resetPair() {
    scores = model.logits[choices[chosen][0]].slice();
    guesses = Array(scores.length).fill('');
    trials = new Map();
    revealed = false;
    $('guessRows').innerHTML=model.vocab.map((w,i)=>'<label><span>'+esc(w)+'</span><select data-i="'+i+'" aria-label="Predicted score direction for '+esc(w)+'"><option value="">No guess</option><option>Up</option><option>Down</option><option>Steady</option></select></label>').join('');
    $('guessRows').querySelectorAll('select').forEach(select=>select.onchange=()=>{guesses[Number(select.dataset.i)]=select.value;renderResult()});
    $('sgdRun').textContent='Update once';
    renderResult();
  }
  function renderResult() {
    const [input,target]=choices[chosen];
    const w=esc(model.vocab[target]), lr=rate();
    const u=onePairUpdate(scores,target,lr);
    const baseline='<p class="meta">BASELINE · EPOCH '+model.epoch+'</p><p class="generated">'+esc(model.vocab[input])+' → '+w+'</p>';
    if (guided && !revealed) {
      result.innerHTML = baseline + '<p class="note">Chance of “' + w + '” before the update <b>' + pct(u.before[target]) + '</b></p>';
      return;
    }
    if(!revealed){
      result.innerHTML=baseline+'<p class="note">Target probability <b>'+pct(u.before[target])+'</b> · pair loss <b>'+f(u.lossBefore)+'</b> nats.</p>'+
      '<table class="compare"><thead><tr><th>Candidate</th><th>Score</th><th>Probability</th></tr></thead><tbody>'+scores.map((z,i)=>'<tr><th>'+esc(model.vocab[i])+'</th><td>'+f(z)+'</td><td>'+pct(u.before[i])+'</td></tr>').join('')+'</tbody></table><p class="note">The score is an adjustable number. Softmax turns the whole row of scores into chances that add up to 100%. Loss measures surprise at the target: the smaller its chance, the larger the loss. Choose Update once and compare the target’s chance and loss.</p>';
      return;
    }
    // Keep the last applied rate on screen while the slider stages the next replay.
    const applied=Array.from(trials.values()).at(-1);
    const {rate:used,update:v}=applied;
    const directions=v.afterScores.map((z,i)=>z>scores[i]?'Up':z<scores[i]?'Down':'Steady');
    const targetGradient = v.gradient[target];
    const reading = used === 0
      ? 'At rate zero the scores stay fixed. The gradient still tells you which way loss would change.'
      : 'The target gradient is '+f(targetGradient)+'. Subtracting the learning rate times this value raises the target score. Compare its probability and loss above.';
    const answered=guesses.filter(Boolean).length;
    const correct=guesses.filter((g,i)=>g===directions[i]).length;
    const perToken=scores.map((z,i)=>{
      const guess=guesses[i], direction=directions[i];
      return '<tr><th scope="row">'+esc(model.vocab[i])+'</th><td>'+f(v.gradient[i])+'</td><td>'+f(z)+' → '+f(v.afterScores[i])+'</td><td>'+pct(v.before[i])+' → '+pct(v.after[i])+'</td><td>'+direction+(guess?' · '+(guess===direction?'correct':'guessed '+guess.toLowerCase()):'')+'</td></tr>';
    }).join('');
    if (guided) {
      result.innerHTML = baseline + '<p class="note">Chance of “' + w + '” <b>' + pct(v.before[target]) + ' → ' + pct(v.after[target]) + '</b></p><p class="note">Stored weight for this pair: '+f(scores[target])+' → '+f(v.afterScores[target])+'.</p>' +
        '<details><summary>See the scores and loss</summary><p class="note">Loss ' + f(v.lossBefore) + ' → ' + f(v.lossAfter) + '</p><p class="note">' + reading + '</p>' +
        (answered ? '<p class="note">' + correct + ' of ' + answered + ' predicted directions correct.</p>' : '') +
        '<div class="sgdScroll" tabindex="0" aria-label="Score changes by candidate"><table class="compare"><thead><tr><th>Candidate</th><th>Gradient</th><th>Score</th><th>Probability</th><th>Direction</th></tr></thead><tbody>' + perToken + '</tbody></table></div></details>';
      return;
    }
    result.innerHTML=baseline+'<p class="meta">APPLIED LEARNING RATE '+used.toFixed(2)+'</p><p class="note">Target probability <b>'+pct(v.before[target])+' → '+pct(v.after[target])+'</b><br>Pair loss <b>'+f(v.lossBefore)+' → '+f(v.lossAfter)+'</b> nats</p>'+
      '<p class="note">'+reading+'</p><p class="note">'+(answered?correct+' of '+answered+' predicted directions correct.':'No directions predicted for this pair.')+'</p>'+
      '<div class="sgdScroll" tabindex="0" aria-label="Score changes by candidate"><table class="compare"><thead><tr><th>Candidate</th><th>Gradient</th><th>Score</th><th>Probability</th><th>Direction</th></tr></thead><tbody>'+perToken+'</tbody></table></div>'+
      '<details><summary>How this update works</summary><p>For each candidate, the gradient is its starting probability minus its target label (1 for “'+w+'”, 0 for the others). Subtract learning rate × gradient from the starting score. Softmax converts the updated scores to probabilities. Pair loss is −ln(target probability).</p><p>Only the score row for “'+esc(model.vocab[input])+'” participates. This experiment uses one example with no regularization. Its loss measures that example alone.</p></details>'+
      '<h3>Replay comparison</h3><table class="compare"><thead><tr><th>Rate</th><th>P('+w+')</th><th>Pair loss</th></tr></thead><tbody>'+[...trials.values()].map(t=>'<tr><th>'+t.rate.toFixed(2)+'</th><td>'+pct(t.update.after[target])+'</td><td>'+f(t.update.lossAfter)+'</td></tr>').join('')+'</tbody></table>';
  }
  if (guided) {
    const details = document.createElement('details');
    details.innerHTML = '<summary>Optional · Explore score directions and step size</summary><p>The learning rate sets the size of the adjustment. Predict which scores move, then replay at a different rate.</p>';
    const rateLabel = controls.querySelector('label[for="sgdRate"]');
    controls.insertBefore(details, rateLabel);
    details.append(rateLabel, $('sgdRate'), $('guessRows').closest('fieldset'));
  }
  $('sgdPair').value=String(chosen);
  $('sgdPair').onchange=e=>{chosen=Number(e.target.value);resetPair()};
  $('sgdRate').oninput=()=>{$('rateLabel').textContent=rate().toFixed(2)};
  $('sgdRun').onclick=()=>{
    const lr=rate();
    trials.delete(lr);
    trials.set(lr,{rate:lr,update:onePairUpdate(scores,choices[chosen][1],lr)});
    revealed=true;
    $('guessRows').querySelectorAll('select').forEach(s=>s.disabled=true);
    $('sgdRun').textContent='Replay update';
    renderResult();
  };
  $('sgdReset').onclick=resetPair;
  resetPair();
}
