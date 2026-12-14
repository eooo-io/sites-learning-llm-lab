function setupHomePrediction() {
  const choices = [...$('homeChoices').querySelectorAll('button')];
  const words = choices.map(button => button.value);
  const target = words.indexOf('rises');
  const feedback = $('homeFeedback');
  const update = $('homeUpdate');
  const continuation = $('homeContinue');
  const format = probability => (100 * probability).toFixed(1) + '%';
  const zeroScores = words.map(() => 0);
  const before = distribution(zeroScores);

  function showForecast(probabilities, trained) {
    $('homeForecastTitle').textContent = trained ? 'Model’s chances after one update' : 'Model’s chances before training';
    $('homeForecast').innerHTML = words.map((word, i) =>
      '<div class="homeChance"' + (trained && i === target ? ' data-observed' : '') + '><span>' + word + '</span>' +
      '<div class="homeTrack" aria-hidden="true"><i style="width:' + (100 * probabilities[i]) + '%"></i></div>' +
      '<span>' + format(probabilities[i]) + '</span></div>'
    ).join('');
  }

  function reset() {
    choices.forEach(button => button.setAttribute('aria-pressed', 'false'));
    $('homeChoices').disabled = false;
    $('homeWord').textContent = '___';
    update.hidden = true;
    continuation.hidden = true;
    feedback.textContent = 'All three words start with the same score.';
    showForecast(before, false);
  }
  choices.forEach(button => {
    button.onclick = () => {
      button.setAttribute('aria-pressed', 'true');
      $('homeChoices').disabled = true;
      $('homeWord').textContent = words[target];
      feedback.textContent = 'You picked “' + button.value + '”. The sentence says “the moon rises”. Teach the model using that observed word.';
      update.hidden = false;
      update.focus({preventScroll: true});
    };
  });

  update.onclick = () => {
    const {after} = onePairUpdate(zeroScores, target, 1);
    showForecast(after, true);
    feedback.textContent = 'Seeing “rises” after “moon” raised its chance from ' + format(before[target]) + ' to ' + format(after[target]) + '. The other two words now share the remaining chance.';
    update.hidden = true;
    continuation.hidden = false;
    continuation.querySelector('a').focus({preventScroll: true});
  };
  $('homeReplay').onclick = () => {
    reset();
    choices[0].focus({preventScroll: true});
  };
  reset();
}
