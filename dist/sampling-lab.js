function setupSamplingLab() {
  const controls = $('controls'), result = $('result');
  $('title').textContent = 'Does drawing a word teach the model?';
  $('intro').textContent = 'This experiment uses a copy of your model at epoch ' + model.epoch + '.';
  $('scope').textContent = 'Next-token chances';
  if (model.vocab.length < 2) {
    controls.innerHTML = '<p>Add at least two different words in <a href="#learn/tokenize">Module 1</a> so there is a choice to sample.</p>';
    result.textContent = 'Waiting for two possible tokens.';
    if (model.vocab.length) addSequenceSampler(controls, model.vocab, model.logits);
    return;
  }
  const scores = model.logits.map(row => row.slice());
  const words = model.vocab.slice();
  const word = i => esc(words[i]);
  const pct = value => (100 * value).toLocaleString('en-US', {maximumSignificantDigits: 6}) + '%';
  const actions = ['Commit prediction', 'Sample one token', 'Restore the original input', 'Train once on this pair', 'Try again'];
  const choices = {
    up: 'It becomes more likely',
    same: 'Its chance stays the same',
    down: 'It becomes less likely'
  };
  controls.innerHTML = '<label for="sampleInput">Original input</label><select id="sampleInput">' +
    words.map((w, i) => '<option value="' + i + '">' + esc(w) + '</option>').join('') +
    '</select><label for="sampleTemp">Temperature · <output id="sampleTempValue"></output></label>' +
    '<input type="range" id="sampleTemp" min=".2" max="2" step=".1" value="' + temp + '">' +
    '<label for="sampleGuess">After one draw, what happens to the chance of drawing that same word again from the original input?</label>' +
    '<select id="sampleGuess"><option value="">Choose a prediction</option>' +
    Object.entries(choices).map(([v, label]) => '<option value="' + v + '">' + label + '</option>').join('') +
    '</select>' + button('sampleAdvance', actions[0]);
  const input = $('sampleInput'), temperature = $('sampleTemp'), guess = $('sampleGuess'), advance = $('sampleAdvance');
  input.value = String(model.ids.get(prompt) ?? 0);
  let phase = 0, target, original, restored, trained;
  function paint() {
    const source = Number(input.value), t = Number(temperature.value);
    const before = original ?? distribution(scores[source], t);
    $('sampleTempValue').textContent = t.toFixed(1);
    input.disabled = temperature.disabled = guess.disabled = phase > 0;
    advance.disabled = !phase && !guess.value;
    advance.textContent = actions[phase];
    let detail = phase === 0 ? 'Choose a prediction before you draw.' : 'Prediction recorded. Draw from the chances below.';
    let columns = [['Before draw', before]];
    if (phase === 2) {
      detail = 'You drew <strong>“' + word(target) + '”</strong> after “' + word(source) +
        '”. Generation now uses “' + word(target) + '” as its input. Restore “' + word(source) + '” at temperature ' +
        t.toFixed(1) + ' to test your prediction.';
      columns = [['Next draw after “' + word(target) + '”', distribution(scores[target], t)]];
    }
    if (phase >= 3) {
      const feedback = {
        up: 'You predicted a rise. Drawing a word uses the scores already in memory. Learning would require an update to those scores.',
        same: 'Your prediction matches the measured chances. With the original input and temperature restored, the model uses exactly the same scores.',
        down: 'You predicted a drop. A draw does not remove a word from the available choices. Its original chance is still available on the next identical trial.'
      };
      detail = feedback[guess.value] + ' For “' + word(source) + ' → ' + word(target) + '”, compare <strong>' +
        pct(before[target]) + ' before</strong> with <strong>' + pct(restored[target]) + ' after the draw</strong>.';
      columns.push(['After draw', restored]);
    }
    if (phase === 4) {
      detail += ' One training step used “' + word(target) + '” as the target after “' + word(source) +
        '”. Its chance is now <strong>' + pct(trained[target]) + '</strong> at the same temperature.';
      columns.push(['After training', trained]);
    }
    const leading = before.indexOf(Math.max(...before));
    let reading = 'Chance of “' + word(leading) + '” after “' + word(source) + '” · ' + pct(before[leading]);
    if (phase === 2) reading = 'Drawn · “' + word(source) + ' → ' + word(target) + '”';
    if (phase >= 3) reading = 'Chance of “' + word(target) + '” · ' + pct(before[target]) + ' before · ' +
      pct(restored[target]) + ' restored' + (phase === 4 ? ' · ' + pct(trained[target]) + ' trained' : '');
    const header = columns.map(([label]) => '<th scope="col">' + label + '</th>').join('');
    const rows = words.map((w, i) => '<tr><th scope="row">' + esc(w) + '</th>' +
      columns.map(([, values]) => '<td>' + pct(values[i]) + '</td>').join('') + '</tr>').join('');
    result.innerHTML = '<p class="meta" data-mobile-reading>' + reading + '</p><p class="note">' + detail + '</p><p class="meta">Input “' +
      word(phase === 2 ? target : source) + '” · Temperature ' + t.toFixed(1) +
      '</p><div class="sgdScroll" tabindex="0" aria-label="Next-token chances"><table class="compare"><thead><tr><th scope="col">Token</th>' +
      header + '</tr></thead><tbody>' + rows + '</tbody></table></div>';
  }
  input.onchange = temperature.oninput = guess.onchange = paint;
  advance.onclick = () => {
    const source = Number(input.value), t = Number(temperature.value);
    if (!phase) {
      if (!guess.value) return;
      original = distribution(scores[source], t);
    } else if (phase === 1) {
      target = drawTokenId(original);
    } else if (phase === 2) {
      restored = distribution(scores[source], t);
    } else if (phase === 3) {
      const update = onePairUpdate(scores[source], target, .6);
      trained = distribution(update.afterScores, t);
    } else {
      original = restored = trained = target = undefined;
      guess.value = '';
    }
    phase = (phase + 1) % actions.length;
    paint();
    if (phase === 0) guess.focus();
  };
  paint();
  addSequenceSampler(controls, words, scores);
}

function drawTokenId(probabilities) {
  let remaining = Math.random();
  const id = probabilities.findIndex(p => (remaining -= p) < 0);
  return id < 0 ? probabilities.length - 1 : id;
}

function addSequenceSampler(controls, words, scores) {
  controls.insertAdjacentHTML('beforeend', '<details><summary>Optional · Generate a longer sequence</summary>' +
    '<p>Each word you draw becomes the input for the next draw. This sampler uses your Module 4 weights at epoch ' +
    model.epoch + '.</p><label for="seqStart">Starting token</label><select id="seqStart">' +
    words.map((w, i) => '<option value="' + i + '">' + esc(w) + '</option>').join('') +
    '</select><label for="seqTemp">Temperature · <output id="seqTempValue"></output></label>' +
    '<input id="seqTemp" type="range" min=".2" max="2" step=".1" value="' + temp + '">' +
    button('seqDraw', 'Draw next token') + button('seqReset', 'Restart sequence', true) +
    '<div id="seqResult" data-presentation-result aria-live="polite"></div></details>');
  const start = $('seqStart'), temperature = $('seqTemp');
  start.value = String(model.ids.get(prompt) ?? 0);
  let sequence = [Number(start.value)];
  function chances() {
    return distribution(scores[sequence.at(-1)], Number(temperature.value));
  }
  function paint() {
    const next = chances().map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    $('seqTempValue').textContent = Number(temperature.value).toFixed(1);
    $('seqReset').disabled = sequence.length === 1;
    $('seqResult').innerHTML = '<p><strong>Sequence</strong> · ' + sequence.map(i => esc(words[i])).join(' ') +
      '</p><p>Next draw uses “' + esc(words[sequence.at(-1)]) + '”. ' + (next.length > 3 ? 'Top three chances' : 'Chances') +
      ' · ' + next.slice(0, 3).map(([p, i]) => esc(words[i]) + ' ' + (100 * p).toFixed(1) + '%').join(', ') + '.</p>';
  }
  start.onchange = $('seqReset').onclick = () => { sequence = [Number(start.value)]; paint(); };
  temperature.oninput = paint;
  $('seqDraw').onclick = () => { sequence.push(drawTokenId(chances())); paint(); };
  paint();
}
