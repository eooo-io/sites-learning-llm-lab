const backwardStages=[
  ['Cross-entropy loss',[], 'The forward pass scores each candidate. For each logit, the loss gradient is its probability minus its target label.'],
  ['Output projection',['readout'],'The normalized final state and the logit gradients determine the gradient of each output weight. The signal travels back through the final RMS normalization.'],
  ['Block 2 · feed-forward',['1down','1up'],'The signal splits at the residual addition. One branch passes straight through. The other passes through the two projections, the active ReLU features, and normalization.'],
  ['Block 2 · attention',['1o','1v','1q','1k'],'The signal flows through the output projection to both heads. Values receive gradients from the weighted mixture. Queries and keys receive gradients through the softmax scores.'],
  ['Block 1 · feed-forward',['0down','0up'],'The first block receives gradients from every visible position used in block 2. Active features pass gradients through the feed-forward branch.'],
  ['Block 1 · attention',['0o','0v','0q','0k'],'The two heads distribute the signal to visible positions. The residual branch also carries a direct gradient back to the input states.'],
  ['Token embeddings',['embed'],'Gradients from every occurrence of a token add into its shared embedding row. The positional signals in this decoder are fixed.']
];
function setupBackwardLab(){
  const vocab=decoderWeights.vocab.slice(1);
  let step=0, applied=null;
  const prompts=['the dog near the gate','the cat near the gate','the bird in the garden','a cow by the window','the dog'];
  $('controls').innerHTML='<label for="bpPrompt">Training prefix</label><select id="bpPrompt">'+prompts.map(t=>'<option>'+t+'</option>').join('')+'</select>'+
    '<label for="bpTarget">Next token to reward</label><select id="bpTarget">'+vocab.map(w=>'<option>'+esc(w)+'</option>').join('')+'</select>'+
    '<label for="bpRate">Learning rate · <output id="bpRateVal">0.010</output></label><input id="bpRate" type="range" min="0" max=".05" step=".001" value=".01">'+
    '<label for="bpStage">Follow the loss backward</label><select id="bpStage">'+backwardStages.map(([name],i)=>'<option value="'+i+'">'+(i+1)+'. '+name+'</option>').join('')+'</select>'+
    button('bpPrev','Previous stage',true)+button('bpNext','Next stage',true)+'<p class="hint" id="bpExplain"></p>'+
    button('bpCalculate','Calculate gradients')+button('bpApply','Apply one update')+'<p class="hint">The optimizer uses the gradients to choose the update. Here it subtracts learning rate × gradient from each weight. Each update starts from the same pretrained weights. Try a surprising target such as “purrs” after the dog prefix. Change the rate and replay.</p>';
  $('bpTarget').value='purrs';
  let trace,tokens,target;
  function compute(){
    tokens=tokenize($('bpPrompt').value);target=vocab.indexOf($('bpTarget').value);
    trace=null;applied=null;step=0;
    const probabilities=distribution(runDecoder(tokens,decoderWeights).at(-1).logits);
    $('result').innerHTML='<h3>Forward pass</h3><p>Chance of “'+esc(vocab[target])+'”: '+(100*probabilities[target]).toFixed(3)+'%. Cross-entropy loss: '+(-Math.log(probabilities[target])).toFixed(4)+' nats.</p><p>Cross-entropy for this single target is the negative natural logarithm of its probability. Calculate gradients to trace this loss backward.</p>';
    $('bpExplain').textContent='';
    for(const id of ['bpStage','bpPrev','bpNext','bpApply']) $(id).disabled=true;
  }
  $('bpCalculate').onclick=()=>{
    trace=decoderGradient(tokens,target);
    applied=null;step=0;
    $('bpStage').disabled=$('bpApply').disabled=false;
    render();
  };
  function render(){
    const [name,keys,explain]=backwardStages[step];
    $('bpStage').value=String(step);$('bpExplain').textContent=explain;
    $('bpPrev').disabled=step===0;$('bpNext').disabled=step===backwardStages.length-1;
    $('bpApply').textContent=applied?'Replay one update':'Apply one update';
    const pct=x=>(100*x).toFixed(3)+'%';
    const fmt=x=>Number(x.toPrecision(5)).toString();
    const before=trace.probs, after=applied?.probs;
    const winner=p=>vocab[p.indexOf(Math.max(...p))];
    const rows=vocab.map((word,i)=>({word,i})).sort((a,b)=>Math.max(before[b.i],after?.[b.i]??0)-Math.max(before[a.i],after?.[a.i]??0));
    const labels=after?['Candidate','Before','After']:['Candidate','Before','∂loss / ∂logit'];
    let panel='<p class="meta">BACKWARD STAGE '+(step+1)+' / 7</p><h3>'+name+'</h3>';
    if(keys.length){
      panel+='<p class="note">One weight per matrix, chosen by largest absolute gradient. Indices start at zero.</p>';
      const weights=keys.map(key=>{
        const g=trace.grad[key];let r=0,c=0;
        g.forEach((row,i)=>row.forEach((v,j)=>{if(Math.abs(v)>Math.abs(g[r][c])){r=i;c=j}}));
        return [key+'['+r+','+c+']',fmt(decoderWeights[key][r][c]),fmt(g[r][c]),applied?fmt(applied.weights[key][r][c]):'—'];
      });
      panel+=numericTable(['Weight','Before','Gradient','After'],weights);
      const first=weights[0];
      panel+='<p class="note">Each weight takes one step opposite its gradient. '+(applied?'For '+first[0]+': '+first[1]+' − '+applied.rate.toFixed(3)+' × ('+first[2]+') ≈ '+first[3]+'.':'Apply the update to see the new weight values.')+'</p>';
      if(step<6)panel+=vector('Gradient passed to the preceding state · '+tokens.at(-1),trace.signals[step-1]);
    }else{
      panel+='<p class="equation">∂loss / ∂logit('+esc(vocab[target])+') = '+fmt(before[target])+' − 1 = '+fmt(trace.dz[target])+'</p>';
    }
    panel+='<h3>Next-token forecast</h3><p class="note">Leading prediction: <b>'+esc(winner(before))+(after?' → '+esc(winner(after)):'')+'</b><br>Target “'+esc(vocab[target])+'”: '+pct(before[target])+(after?' → '+pct(after[target]):'')+
      '<br>Example loss: '+(-Math.log(before[target])).toFixed(4)+(after?' → '+(-Math.log(after[target])).toFixed(4):'')+' nats</p>'+
      (applied?'<p class="meta">APPLIED RATE '+applied.rate.toFixed(3)+'</p>':'')+
      numericTable(labels,rows.map(({word,i})=>[esc(word),pct(before[i]),after?pct(after[i]):fmt(trace.dz[i])]));
    $('result').innerHTML=panel;
  }
  $('bpTarget').onchange=$('bpPrompt').onchange=compute;
  $('bpStage').onchange=e=>{step=+e.target.value;render()};
  $('bpPrev').onclick=()=>{step--;render()};$('bpNext').onclick=()=>{step++;render()};
  $('bpRate').oninput=e=>{$('bpRateVal').textContent=(+e.target.value).toFixed(3)};
  $('bpApply').onclick=()=>{
    const rate=+$('bpRate').value,weights=decoderUpdate(trace.grad,rate);
    applied={rate,weights,probs:distribution(runDecoder(tokens,weights).at(-1).logits)};
    render();
  };
  compute();
}
