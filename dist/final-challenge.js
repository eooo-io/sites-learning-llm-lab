const finalMode=new URLSearchParams(location.search).get('final')==='1';
const finalKey='llm-lab-final-v1';
function finalHistory(){try{return JSON.parse(localStorage.getItem(finalKey))||[]}catch{return []}}
function showFinalHistory(){
  const h=finalHistory();
  el('finalHistory').textContent=h.length?'Completed attempts on this browser: '+h.map(x=>x.score+'/3').join(', ')+'.':'This is your first recorded attempt.';
}
function setupFinal(){
  document.title='Final challenge · LLM Lab';
  document.querySelector('.course>.eyebrow').textContent='PRACTICAL FINAL CHALLENGE';
  document.querySelector('.course h1').textContent='Defend a checkpoint.';
  document.querySelector('.course .lead').textContent='Predict which recipe will achieve the lowest validation loss. Train both, then choose the checkpoint with the lowest recorded validation loss across both recipes. Commit your evidence before opening the test set.';
  el('hypothesis').required=true;el('hypothesis').placeholder='Predict a recipe and give a reason.';
  document.querySelector('label[for=hypothesis]').textContent='Initial prediction · recorded, ungraded';
  el('settings').querySelector('p').textContent='Each attempt gets a fresh random seed. Both recipes share that initialization, the shuffled training targets and the epoch budget. Choose two different learning rates for this challenge.';
  el('settings').insertAdjacentHTML('beforebegin','<p>Three decisions earn one point each: select the validation minimum, compare the recipes correctly at your epoch, and interpret the held-out result. Your prediction and written reasoning are saved for reflection. The test score earns no points.</p><p id="finalHistory"></p>');
  el('lock').insertAdjacentHTML('beforebegin','<label for="comparison">At this epoch, how does your recipe’s validation loss compare with the other recipe?</label><select id="comparison"><option value="">Choose an observation</option><option value="lower">Lower</option><option value="higher">Higher</option><option value="tie">Equal at the displayed precision</option></select><label for="testMeaning">What can this reserved test set tell you?</label><select id="testMeaning"><option value="">Choose an interpretation</option><option value="guarantee">Whether this is the best possible recipe for any corpus</option><option value="estimate">How the chosen checkpoint fares on these unseen combinations</option><option value="tune">Which epoch to choose after trying them all on the test set</option></select>');
  el('comparison').onchange=el('testMeaning').onchange=inspect;
  showFinalHistory();
}
function gradeFinal(d){
  const selected=frames[d.epoch][d.arm].val, other=frames[d.epoch][1-d.arm].val;
  const minimum=Math.min(...frames.flat().map(f=>f.val));
  const expected=fmt(selected)===fmt(other)?'tie':selected<other?'lower':'higher';
  const minimumOK=fmt(selected)===fmt(minimum);
  const criteria=[
    [minimumOK,'Checkpoint selection','Selected validation loss '+fmt(selected)+'; lowest recorded '+fmt(minimum)+'. Ties at displayed precision count.'],
    [el('comparison').value===expected,'Reading the evidence','At epoch '+d.epoch+' the selected recipe scored '+fmt(selected)+' versus '+fmt(other)+' for the other recipe.'],
    [el('testMeaning').value==='estimate','Interpreting the test','Four unseen sentences give a limited estimate on this synthetic task. Using their scores to tune the model would turn them into validation data.']
  ];
  const score=criteria.filter(c=>c[0]).length;
  const attempt={seed:config.seed,score,criteria,initialPrediction:config.hypothesis,decision:d,evidence:el('comparison').value,interpretation:el('testMeaning').value};
  try{localStorage.setItem(finalKey,JSON.stringify([...finalHistory(),attempt]))}catch{}
  showFinalHistory();report.assessment=attempt;
  const summary=document.createElement('section');summary.id='finalGrade';
  const h=document.createElement('h3');h.textContent='Decision score: '+score+' / 3';summary.append(h);
  for(const [pass,name,why] of criteria){const line=document.createElement('p');line.textContent=(pass?'✓ ':'Review · ')+name+'. '+why;summary.append(line)}
  const reflection=document.createElement('p');reflection.textContent='Your initial prediction: '+config.hypothesis;summary.append(reflection);
  const link=document.createElement('a');link.href='checks.html';link.textContent='Return to knowledge checks';summary.append(link);
  el('decision').append(summary);
}
