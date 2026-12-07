// Apply one SGD step, then differentiate the second example at the new checkpoint.
function sequentialDecoderSteps(firstGradient, secondExample, rate) {
  const first=decoderUpdate(firstGradient,rate);
  const [prefix,target]=secondExample;
  const secondGradient=decoderGradient(tokenize(prefix),decoderWeights.vocab.indexOf(target)-1,first).grad;
  return {first,secondGradient,final:decoderUpdate(secondGradient,rate,first)};
}
function setupOrderLab() {
  const state=batchSelection, vocab=decoderWeights.vocab.slice(1);
  const options=batchExamples.map(([p,t],i)=>'<option value="'+i+'">'+esc(p)+' → '+esc(t)+'</option>').join('');
  $('controls').innerHTML='<label for="orderA">Training example A</label><select id="orderA">'+options+'</select>'+
    '<label for="orderB">Training example B</label><select id="orderB">'+options+'</select>'+
    '<label for="orderRate">Batch learning rate · <output id="orderRateValue"></output></label><input id="orderRate" type="range" min="0" max=".05" step=".001">'+
    '<label for="stepScale">Learning rate for each sequential step</label><select id="stepScale"><option value="1">Same rate as the batch</option><option value="0.5">Half the batch rate</option></select>'+
    '<label for="orderProbe">Inspect predictions on</label><select id="orderProbe"><option value="0">Prefix from A</option><option value="1">Prefix from B</option></select>'+
    '<p class="hint">Compare A then B with B then A to isolate order. Both take two steps. Half-rate steps also match the mini-batch’s total learning-rate budget. Every replay starts at the pretrained checkpoint.</p>';
  $('orderA').value=state.a;$('orderB').value=state.b;$('orderProbe').value=state.probe;$('orderRate').value=state.rate;
  let examples,traces,mean,ab,ba,batch;
  function choose(){
    state.a=+$('orderA').value;state.b=+$('orderB').value;
    examples=[batchExamples[state.a],batchExamples[state.b]];
    traces=examples.map(([p,t])=>decoderGradient(tokenize(p),vocab.indexOf(t)));
    mean=combineExampleGradients(traces[0].grad,traces[1].grad).mean;
    replay();
  }
  function replay(){
    const rate=+$('orderRate').value, step=rate*Number($('stepScale').value);
    state.rate=rate;
    $('orderRateValue').textContent=rate.toFixed(3);
    batch=decoderUpdate(mean,rate);
    ab=sequentialDecoderSteps(traces[0].grad,examples[1],step);
    ba=sequentialDecoderSteps(traces[1].grad,examples[0],step);
    display();
  }
  function display(){
    state.probe=+$('orderProbe').value;
    const [prefix,target]=examples[state.probe],tokens=tokenize(prefix), id=vocab.indexOf(target);
    const predict=m=>distribution(runDecoder(tokens,m).at(-1).logits);
    const probs=[traces[state.probe].probs,predict(batch),predict(ab.final),predict(ba.final)];
    const winner=p=>vocab[p.indexOf(Math.max(...p))];
    const pct=x=>(100*x).toFixed(3)+'%';
    const aTop=winner(probs[2]),bTop=winner(probs[3]);
    const difference=probs[2].map((v,i)=>Math.abs(v-probs[3][i]));
    const max=Math.max(...difference);
    const verdict=aTop!==bTop?'Order changes the top token':max===0?'Both orders give identical forecasts':'Same top token, different probabilities';
    const names=['Pretrained','One mini-batch','A then B','B then A'];
    const sorted=vocab.map((_,i)=>i).sort((i,j)=>Math.max(...probs.map(p=>p[j]))-Math.max(...probs.map(p=>p[i])));
    const stepRate=state.rate*Number($('stepScale').value);
    $('result').innerHTML='<p class="meta">PREDICTING AFTER “'+esc(prefix)+'”</p><h3>'+verdict+'</h3><p class="note">A then B predicts <b>'+esc(aTop)+'</b>; B then A predicts <b>'+esc(bTop)+'</b>. '+(max===0?'':('Largest probability gap: '+(100*max).toFixed(3)+' percentage points for “'+esc(vocab[difference.indexOf(max)])+'”.'))+'</p>'+
      numericTable(['Training path','Top token','P('+esc(target)+')','Loss (nats)'],probs.map((p,i)=>[names[i],esc(winner(p)),pct(p[id]),(-Math.log(p[id])).toFixed(4)]))+
      '<h3>Follow the two steps</h3><p class="note">Target probability for “'+esc(target)+'” at each checkpoint. Sequential rate: '+stepRate.toFixed(4)+' per step. The second example’s gradient is recomputed after the first update.</p>'+
      numericTable(['Order','Start','After first','After second'],[[ 'A then B',pct(probs[0][id]),pct(predict(ab.first)[id]),pct(probs[2][id])],['B then A',pct(probs[0][id]),pct(predict(ba.first)[id]),pct(probs[3][id])]])+
      '<details><summary>Compare all next-token probabilities</summary>'+numericTable(['Candidate','Batch','A then B','B then A'],sorted.map(i=>[esc(vocab[i]),...probs.slice(1).map(p=>pct(p[i]))]))+'</details>';
  }
  $('orderA').onchange=$('orderB').onchange=choose;
  $('orderRate').oninput=$('stepScale').onchange=replay;
  $('orderProbe').onchange=display;
  choose();
}
