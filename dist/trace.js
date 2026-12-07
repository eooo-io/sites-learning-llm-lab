const traceSteps=['Look up vectors','Score the keys','Normalize scores','Mix the values','Predict a token'];
const traceState={step:0,edited:false,source:1,dimension:0};
const fixed=x=>x.toFixed(3);
function vector(label,values){
  return '<div class="vec"><strong>'+esc(label)+'</strong><div>'+values.map((v,i)=>'<span title="Dimension '+(i+1)+'"><small>'+String(i+1).padStart(2,'0')+'</small>'+fixed(v)+'</span>').join('')+'</div></div>';
}
function numericTable(labels,rows){
  return '<div class="numberwrap"><table class="numtable"><thead><tr>'+labels.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map((x,i)=>i?'<td>'+x+'</td>':'<th scope="row">'+x+'</th>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function headDiagram(r,src,step){
  const selected=r.visible.at(-1), word=r.visible[src], top=head.vocab[r.probs.indexOf(Math.max(...r.probs))+1];
  const short=t=>esc(t.length>11?t.slice(0,10)+'…':t);
  const node=(x,y,w,text,active=false)=>'<g class="'+(active?'hot':'')+'"><rect x="'+x+'" y="'+y+'" width="'+w+'" height="28"/><text x="'+(x+w/2)+'" y="'+(y+18)+'">'+text+'</text></g>';
  return '<svg class="headgraph" role="img" aria-label="Forward pass from query and source tokens through query, key and value projections, score, attention weights, context vector and output." viewBox="0 0 370 336"><defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="var(--eooo-muted)"/></marker></defs><g class="wires">'+
 ['M60 38V66','M248 38V48H183V66','M248 38V48H311V66','M60 94V108H126V128','M183 94V108H126V128','M126 156V178','M126 206V218H202V235','M311 94V218H202V235','M202 263V286'].map(d=>'<path d="'+d+'" marker-end="url(#tip)"/>').join('')+'</g>'+
 node(5,10,110,'Read: '+short(selected))+node(174,10,148,'Source: '+short(word))+
 node(8,66,104,'Query Q',step===0)+node(131,66,104,'Key K',step===0)+node(259,66,104,'Value V',step===0)+
 node(43,128,166,'Scaled score + bias',step===1)+node(43,178,166,'Softmax over positions',step===2)+
 node(108,235,188,'Context · 12 dimensions',step===3)+node(75,286,254,'Output softmax · '+short(top),step===4)+'</svg>';
}
function stepContent(r,src){
  const {step,dimension:d}=traceState;
  const pos=r.visible.length-1,source=r.visible[src],read=r.visible[pos];
  const token=i=>(i+1)+' · '+esc(r.visible[i]);
  if(step===0)return '<p>The selected word supplies the query. Each visible position supplies its own key and value. These are learned table rows in this miniature. Choose another source position to inspect its rows.</p>'+
    vector('Q · '+read,r.query)+vector('K · '+source,r.keys[src])+vector('V · '+source,r.values[src]);
  if(step===1)return '<p>Multiply the query and key component by component, then sum the 12 products. Scale the sum by √12 and add the position bias. Here, a source one position farther back gets another −0.1.</p>'+
    '<p class="equation">score('+esc(source)+') = '+fixed(r.dots[src])+' / √12 + ('+fixed(r.biases[src])+') = <b>'+fixed(r.scores[src])+'</b></p>'+
    vector('Q × K · component products',r.query.map((q,j)=>q*r.keys[src][j]));
  if(step===2){
    const max=Math.max(...r.scores),exps=r.scores.map(x=>Math.exp(x-max)),sum=exps.reduce((a,b)=>a+b,0);
    return '<p>Softmax turns the visible scores into shares of one total. Subtracting the largest score before exponentiation keeps the calculation stable and preserves the probabilities.</p>'+
      '<p class="equation">weight('+esc(source)+') = '+fixed(exps[src])+' / '+fixed(sum)+' = <b>'+fixed(r.weights[src])+'</b></p>'+
      numericTable(['Position','Score','exp(score − max)','Weight'],r.visible.map((_,i)=>[token(i),fixed(r.scores[i]),fixed(exps[i]),(100*r.weights[i]).toFixed(2)+'%']));
  }
  if(step===3)return '<p>Multiply each value vector by its attention weight, then add across positions. Inspect one dimension to see the sum that produces that coordinate of the context vector.</p>'+
    '<label for="traceDim">Context dimension</label><select id="traceDim">'+r.mixed.map((_,j)=>'<option value="'+j+'" '+(j===d?'selected':'')+'>'+(j+1)+'</option>').join('')+'</select>'+
    numericTable(['Position','Weight','Value ['+(d+1)+']','Contribution'],r.values.map((v,i)=>[token(i),fixed(r.weights[i]),fixed(v[d]),fixed(r.weights[i]*v[d])]))+
    '<p class="equation">Sum of contributions = <b>'+fixed(r.mixed[d])+'</b></p>'+vector('Context · weighted sum of values',r.mixed);
  const ranked=r.logits.map((_,i)=>i).sort((a,b)=>r.logits[b]-r.logits[a]), win=ranked[0];
  return '<p>The output projection takes one dot product per vocabulary candidate. A second softmax runs across candidate tokens. Its largest probability gives the leading prediction.</p>'+
    '<p class="equation">context · output column for “'+esc(head.vocab[win+1])+'” = <b>'+fixed(r.logits[win])+'</b></p>'+
    vector('Output column · '+head.vocab[win+1],head.out.map(row=>row[win+1]))+
    numericTable(['Candidate','Logit','Probability'],ranked.map(i=>[esc(head.vocab[i+1]),fixed(r.logits[i]),(100*r.probs[i]).toPrecision(4)+'%']));
}
function showTrace(before,after){
  const host=$('trace'),s=traceState;
  const r=s.edited?after:before;
  s.source=Math.min(s.source,r.visible.length-1);
  const refresh=(focus)=>{showTrace(before,after);if(focus)$(focus)?.focus({preventScroll:true})};
  const expanded=host.querySelector('.fullModel')?.open;
  host.innerHTML='<div class="traceintro"><div class="eyebrow">MODEL INSPECTOR</div><h2 id="traceTitle" tabindex="-1">Trace one prediction</h2><p>Follow the calculation after <strong>'+esc(r.visible.at(-1))+'</strong> at position '+r.visible.length+'. Switch sentences to replay the same step with your edit.</p></div>'+
    '<div class="traceSelectors"><div><label for="traceRun">Sentence to inspect</label><select id="traceRun"><option value="original">Original</option><option value="edited">Edited</option></select></div><div><label for="traceSource">Key and value source</label><select id="traceSource">'+r.visible.map((t,i)=>'<option value="'+i+'">'+(i+1)+' · '+esc(t)+'</option>').join('')+'</select></div></div>'+
    '<div class="traceSteps" aria-label="Calculation steps">'+traceSteps.map((n,i)=>'<button id="traceStep'+i+'" aria-current="'+(s.step===i?'step':'false')+'">'+(i+1)+'. '+n+'</button>').join('')+'</div>'+
    '<div class="traceGrid"><figure><figcaption>Single-head network</figcaption>'+headDiagram(r,s.source,s.step)+'<p>One source branch is expanded here. Every visible position contributes to the context vector. The highlighted operation matches the current step.</p></figure>'+
    '<div class="calculation"><div class="eyebrow">STEP '+(s.step+1)+' OF 5</div><h3>'+traceSteps[s.step]+'</h3>'+stepContent(r,s.source)+'<p class="rounding">Readouts are rounded. The model uses the unrounded values.</p></div></div>'+
    '<div class="tracePager"><button id="tracePrev" class="btn secondary" '+(s.step===0?'disabled':'')+'>Previous step</button><button id="traceNext" class="btn" '+(s.step===4?'disabled':'')+'>Next step</button></div>';
  host.insertAdjacentHTML('beforeend','<details class="fullModel"><summary>See the hidden layers of a full decoder transformer</summary><p>This schematic shows a common pre-normalization decoder. The calculations above come from the smaller single-head network.</p><div class="layerMap"><div><strong>Input</strong><span>Token IDs → token embeddings</span></div><div class="stack"><strong>Hidden layers · repeat for each block</strong><span>Normalize → causal multi-head attention → add the residual input</span><span>Normalize → feed-forward network → add the residual input</span><small>Each block passes one updated hidden vector per position to the next block. Positional information enters through embeddings or the attention computation, depending on the architecture.</small></div><div><strong>Output</strong><span>Final normalization → vocabulary projection → logits → softmax</span></div></div></details>');
  host.querySelector('.fullModel').open=Boolean(expanded);
  $('traceRun').value=s.edited?'edited':'original';$('traceSource').value=String(s.source);
  $('traceRun').onchange=e=>{s.edited=e.target.value==='edited';refresh('traceRun')};
  $('traceSource').onchange=e=>{s.source=+e.target.value;refresh('traceSource')};
  if($('traceDim'))$('traceDim').onchange=e=>{s.dimension=+e.target.value;refresh('traceDim')};
  const move=i=>{s.step=i;refresh('traceStep'+i)};
  traceSteps.forEach((_,i)=>$('traceStep'+i).onclick=()=>move(i));
  $('tracePrev').onclick=()=>move(s.step-1);$('traceNext').onclick=()=>move(s.step+1);
}
