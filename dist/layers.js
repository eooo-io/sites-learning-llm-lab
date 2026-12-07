const layerState={stage:0,key:null,data:null};
const layerNames=['Input embedding','Self-attention','Feed-forward','Self-attention','Feed-forward','Next-token forecast'];
function layerLabel(i){return i>0&&i<5?'Block '+(i<=2?'1':'2')+' · '+layerNames[i]:layerNames[i]}
function layerBars(s) {
  const cols=s.kind==='input'?['Token','Position','Input state']:s.kind==='output'?['Final state','Normalized']:['Incoming','Update','After addition'];
  const vectors=s.update?[s.before,s.update,s.after]:[s.before,s.after];
  const max=Math.max(.00001,...vectors.flat().map(Math.abs));
  return '<div class="coordinateTable"><table><thead><tr><th>Dim.</th>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+
    s.after.map((_,i)=>'<tr><th scope="row">'+(i+1)+'</th>'+vectors.map(v=>{const x=v[i],w=48*Math.abs(x)/max;
      return '<td><span>'+fixed(x)+'</span><i aria-hidden="true" style="--start:'+(x<0?50-w:50)+'%;--width:'+w+'%"></i></td>';
    }).join('')+'</tr>').join('')+'</tbody></table></div>';
}
function layerDetail(s,tokens) {
  if(s.kind==='input')return '<p>The input combines the learned word vector with a position signal. Compare Original and Edited at the same final word: its input embedding stays identical even when an earlier word changes.</p>';
  if(s.kind==='attention')return '<p>Two heads read the normalized states of visible positions. Each forms its own weighted mixture. Their concatenated outputs are projected into an eight-number update and added to the incoming state.</p>'+
    '<details open><summary>Where each head attends</summary>'+numericTable(['Visible position','Head 1','Head 2'],tokens.map((t,i)=>[(i+1)+' · '+esc(t),...(s.weights.map(w=>(w[i]*100).toFixed(1)+'%'))]))+'</details>';
  if(s.kind==='ffn')return '<p>At this position, the network normalizes the state, expands eight coordinates to sixteen, and applies ReLU, which sets negative activations to zero. It projects those features back to eight coordinates and adds the update.</p><details><summary>Inspect the 16 activated features</summary>'+vector('After ReLU',s.features)+'</details>';
  return '<p>The decoder normalizes the last hidden state, projects it to one logit per candidate token, and applies softmax. This is the model’s actual next-token distribution.</p>';
}
function drawDecoder(tokens,edited){
  const panel=$('decoderLab');
  const key=JSON.stringify(tokens);
  if(key!==layerState.key){layerState.data=runDecoder(tokens);layerState.key=key}
  const index=layerState.stage, s=layerState.data[index], isOutput=s.kind==='output';
  const scores=isOutput?s.logits:project(rms(s.after),decoderWeights.readout);
  const probabilities=distribution(scores);
  const rankings=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]);
  const unknown=tokens.filter(t=>!decoderWeights.vocab.includes(t));
  function stepButton(i){return '<button type="button" id="layerStep'+i+'" aria-current="'+(i===index?'step':'false')+'">'+layerNames[i]+'</button>'}
  panel.innerHTML='<div class="decoderhead"><span class="eyebrow">TRAINED DECODER · 2 BLOCKS / 2 HEADS</span><h3 id="decoderTitle" tabindex="-1">Follow a word through the layers</h3><p>This second model learned from the same 48 animal sentences. Each position carries an eight-number state. Follow the selected position and compare the update written by each operation.</p></div>'+
    '<div class="traceSelectors"><div><label for="decoderWord">Word to follow</label><select id="decoderWord">'+tokenize(attentionDemo.sentence).map((w,i)=>'<option value="'+i+'">'+(i+1)+' · '+esc(edited&&attentionDemo.selected>0&&i===attentionDemo.edit?tokenize(attentionDemo.replacement)[0]:w)+'</option>').join('')+'</select></div><div><label for="decoderRun">Sentence version</label><select id="decoderRun"><option value="original">Original</option><option value="edited">Edited</option></select></div></div>'+
    '<p class="decoderPrefix">Visible prefix · <b>'+tokens.map(esc).join(' ')+'</b></p>'+
    (unknown.length?'<p>Unfamiliar tokens use the shared zero word embedding: '+[...new Set(unknown)].map(esc).join(', ')+'.</p>':'')+
    '<div class="decoderGrid"><div class="decoderMap" role="group" aria-label="Decoder computation path"><div><small>INPUT</small>'+stepButton(0)+'</div>'+
    [1,2].map((n)=>'<div><small>HIDDEN BLOCK '+n+'</small>'+stepButton(2*n-1)+stepButton(2*n)+'</div>').join('')+
    '<div><small>OUTPUT</small>'+stepButton(5)+'</div></div>'+
    '<div class="decoderInspect"><p class="eyebrow">POSITION '+tokens.length+' · '+esc(tokens.at(-1))+'</p><h4>'+layerLabel(index)+'</h4>'+layerDetail(s,tokens)+layerBars(s)+
    '<p class="rounding">Bars share one scale within this step. Left of center is negative. Values are rounded to three decimals.</p></div></div>'+
    '<div class="readout"><h4>'+(isOutput?'Final prediction':'Intermediate forecast probe')+'</h4>'+
    (isOutput?'':'<p>What would this state predict if the decoder stopped here? This probe applies the final normalization and output weights early. The model continues through the remaining stages.</p>')+
    numericTable(['Candidate','Logit','Probability'],rankings.slice(0,5).map(i=>[esc(decoderWeights.vocab[i+1]),fixed(scores[i]),(100*probabilities[i]).toFixed(2)+'%']))+'</div>'+
    '<div class="tracePager"><button class="btn secondary" id="layerBack" '+(index===0?'disabled':'')+'>Previous stage</button><button class="btn" id="layerNext" '+(isOutput?'disabled':'')+'>Next stage</button></div>';
  $('decoderWord').value=String(attentionDemo.selected);$('decoderRun').value=edited?'edited':'original';
  $('decoderWord').onchange=e=>{attentionDemo.selected=+e.target.value;syncAttention();$('decoderWord').focus({preventScroll:true})};
  $('decoderRun').onchange=e=>{traceState.edited=e.target.value==='edited';attentionOutput();$('decoderRun').focus({preventScroll:true})};
  const move=i=>{layerState.stage=i;drawDecoder(tokens,edited);$('layerStep'+i).focus({preventScroll:true})};
  layerNames.forEach((_,i)=>$('layerStep'+i).onclick=()=>move(i));
  $('layerBack').onclick=()=>move(index-1);$('layerNext').onclick=()=>move(index+1);
}
