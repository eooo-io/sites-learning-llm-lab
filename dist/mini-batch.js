// Both examples are differentiated at the same checkpoint. Plain SGD uses the
// elementwise mean because the objective is the mean of the two example losses.
function combineExampleGradients(a,b) {
  const mean={}, conflicts=[];
  for(const [key,matrix] of Object.entries(a)){
    mean[key]=matrix.map((row,i)=>row.map((ga,j)=>{
      const gb=b[key][i][j];
      if(ga*gb<0)conflicts.push({key,i,j,strength:Math.min(Math.abs(ga),Math.abs(gb))});
      return (ga+gb)/2;
    }));
  }
  conflicts.sort((x,y)=>y.strength-x.strength);
  return {mean,conflicts};
}
const batchExamples=[
  ['the dog near the gate','purrs'],['the cat near the gate','barks'],
  ['the dog near the gate','barks'],['the cat near the gate','purrs'],
  ['the dog near the gate','sings'],['the bird in the garden','sings'],
  ['a cow by the window','moos'],['the dog','purrs']
];
const batchSelection={a:0,b:1,probe:0,rate:.01};
function setupMiniBatch(){
  const vocab=decoderWeights.vocab.slice(1);
  const options=batchExamples.map(([prefix,target],i)=>'<option value="'+i+'">'+esc(prefix)+' → '+esc(target)+'</option>').join('');
  $('controls').innerHTML='<label for="miniA">Training example A</label><select id="miniA">'+options+'</select>'+
    '<label for="miniB">Training example B</label><select id="miniB">'+options+'</select>'+
    '<label for="miniWeight">Shared weight to inspect</label><select id="miniWeight"></select>'+
    '<p id="miniConflict" class="hint"></p><label for="miniRate">Learning rate · <output id="miniRateValue">0.010</output></label><input id="miniRate" type="range" min="0" max=".05" step=".001" value=".01">'+
    '<label for="miniProbe">Inspect predictions on</label><select id="miniProbe"><option value="0">Prefix from A</option><option value="1">Prefix from B</option></select>'+
    '<p class="hint">Each comparison starts from the pretrained decoder. A alone, B alone, and the mini-batch each take exactly one update. Every weight uses the same learning rate.</p>';
  $('miniA').value=batchSelection.a;$('miniB').value=batchSelection.b;
  $('miniRate').value=batchSelection.rate;$('miniProbe').value=batchSelection.probe;
  let examples,traces,combined,weights,forecasts;
  const fmt=n=>Number(n.toPrecision(5)).toString();
  const percent=n=>(100*n).toFixed(3)+'%';
  function coordinate(w){
    if(w.key==='embed')return 'Embedding “'+decoderWeights.vocab[w.i]+'” · dim '+(w.j+1);
    return w.key+'['+w.i+','+w.j+']';
  }
  function chooseExamples(){
    batchSelection.a=+$('miniA').value;batchSelection.b=+$('miniB').value;
    examples=[$('miniA'),$('miniB')].map(el=>batchExamples[Number(el.value)]);
    traces=examples.map(([prefix,target])=>decoderGradient(tokenize(prefix),vocab.indexOf(target)));
    combined=combineExampleGradients(traces[0].grad,traces[1].grad);
    weights=combined.conflicts.slice(0,24);
    if(!weights.length){
      // For identical examples the most active weight illustrates agreement.
      let best={key:'readout',i:0,j:0,strength:-1};
      for(const [key,m] of Object.entries(combined.mean))m.forEach((row,i)=>row.forEach((g,j)=>{
        if(Math.abs(g)>best.strength)best={key,i,j,strength:Math.abs(g)};
      }));
      weights=[best];
    }
    $('miniWeight').innerHTML=weights.map((w,i)=>'<option value="'+i+'">'+esc(coordinate(w))+'</option>').join('');
    $('miniConflict').textContent=combined.conflicts.length?
      combined.conflicts.length+' weights receive opposite signs. Listed first are the weights where both examples exert the strongest opposing gradients.':
      'These examples have no opposing gradients. Inspect their strongest shared update, or choose a different example.';
    updateModels();
  }
  function updateModels(){
    const rate=Number($('miniRate').value);
    batchSelection.rate=rate;
    $('miniRateValue').textContent=rate.toFixed(3);
    const models=[traces[0].grad,traces[1].grad,combined.mean].map(g=>decoderUpdate(g,rate));
    forecasts=examples.map(([prefix],i)=>[traces[i].probs,...models.map(m=>distribution(runDecoder(tokenize(prefix),m).at(-1).logits))]);
    display();
  }
  function display(){
    const {key,i,j}=weights[Number($('miniWeight').value)], rate=Number($('miniRate').value);
    const gs=[traces[0].grad[key][i][j],traces[1].grad[key][i][j],combined.mean[key][i][j]];
    const names=['A alone','B alone','Mini-batch'];
    const before=decoderWeights[key][i][j], probe=Number($('miniProbe').value);
    batchSelection.probe=probe;
    const probs=forecasts[probe], [prefix,target]=examples[probe], targetId=vocab.indexOf(target);
    const top=p=>vocab[p.indexOf(Math.max(...p))];
    const conditions=['Pretrained',...names];
    const max=Math.max(...gs.map(Math.abs),1e-20);
    const bars=gs.map((g,k)=>{const width=48*Math.abs(g)/max;
      return '<div class="gradientRow"><span>'+names[k]+'</span><i aria-hidden="true" style="--left:'+(g<0?50-width:50)+'%;--span:'+width+'%"></i><b>'+fmt(g)+'</b></div>';
    }).join('');
    const rows=probs.map((p,k)=>[conditions[k],esc(top(p)),percent(p[targetId]),(-Math.log(p[targetId])).toFixed(4)]);
    const sorted=vocab.map((_,idx)=>idx).sort((a,b)=>probs[3][b]-probs[3][a]);
    $('result').innerHTML='<p class="meta">SAME PARAMETER · SAME STARTING WEIGHTS</p><h3>'+esc(coordinate(weights[Number($('miniWeight').value)]))+'</h3>'+
      '<div class="gradBars">'+bars+'</div><p class="note">Mean gradient = ('+fmt(gs[0])+' + ('+fmt(gs[1])+')) / 2 = <b>'+fmt(gs[2])+'</b>. A positive gradient moves the weight down. A negative gradient moves it up.</p>'+
      numericTable(['Update','Weight before','Change','Weight after'],gs.map((g,k)=>[names[k],fmt(before),fmt(-rate*g),fmt(before-rate*g)]))+
      '<h3>Next-token prediction</h3><p class="note">Prefix: “'+esc(prefix)+'” · observed target: “'+esc(target)+'”. Each forecast uses all updated parameters.</p>'+
      numericTable(['Update','Top token','P('+esc(target)+')','Loss (nats)'],rows)+
      '<details><summary>Compare every candidate token</summary>'+numericTable(['Token','Before','A alone','B alone','Mini-batch'],sorted.map(idx=>[esc(vocab[idx]),...probs.map(p=>percent(p[idx]))]))+'</details>';
  }
  $('miniA').onchange=$('miniB').onchange=chooseExamples;
  $('miniRate').oninput=updateModels;
  $('miniWeight').onchange=$('miniProbe').onchange=display;
  chooseExamples();
}
