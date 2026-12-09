const attentionDemo={sentence:"the dog near the gate",selected:4,edit:1,replacement:"cat"};
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
function attend(tokens,position,outputWeights=head.out){
  const visible=tokens.slice(0,position+1);
  const ids=visible.map(t=>Math.max(0,head.vocab.indexOf(t)));
  const query=head.q[ids.at(-1)];
  const keys=ids.map(id=>head.k[id]), values=ids.map(id=>head.v[id]);
  const dots=keys.map(key=>dot(query,key));
  const biases=ids.map((_,i)=>.1*(i-position));
  const scores=dots.map((value,i)=>value/Math.sqrt(query.length)+biases[i]);
  const weights=distribution(scores);
  const mixed=query.map((_,j)=>weights.reduce((s,w,i)=>s+w*values[i][j],0));
  const logits=head.vocab.slice(1).map((_,i)=>mixed.reduce((s,x,j)=>s+x*outputWeights[j][i+1],0));
  return {visible,ids,query,keys,values,dots,biases,scores,weights,mixed,logits,probs:distribution(logits)};
}
function setupAttention(){
  const s=attentionDemo;
  $('controls').innerHTML='<label for="sentence">Original sentence</label><textarea id="sentence" maxlength="300" rows="2"></textarea><label>Inspect a position</label><div id="positions" class="positions"></div><div class="row"><div><label for="earlier">Earlier token</label><select id="earlier"></select></div><div><label for="replacement">Replace with</label><input id="replacement" type="text" maxlength="50"></div></div><p class="hint" id="editHelp"></p><button id="openTrace" class="btn">Trace this prediction</button><button id="openDecoder" class="btn secondary">Explore transformer layers</button><details><summary>Model vocabulary and setup</summary><p>A single attention head learned from 48 synthetic sentences about eight animals. It predicts words from this vocabulary. Unseen inputs share a zero vector, so two unfamiliar words behave alike.</p><p id="vocabulary"></p><p>The head compares query and key vectors, adds a small recency bias, and applies softmax. It averages value vectors using those weights, then projects the result to vocabulary scores.</p></details>';
  $('openDecoder').onclick=()=>{const diagram=$('trace').querySelector('.fullModel');diagram.open=true;diagram.scrollIntoView({block:'start'});diagram.querySelector('summary').focus({preventScroll:true})};
  $('openTrace').onclick=()=>{$('traceTitle').focus();$('trace').scrollIntoView({block:'start'})};
  $('vocabulary').textContent=head.vocab.slice(1).join(' · ');
  $('sentence').value=s.sentence;$('replacement').value=s.replacement;
  $('sentence').oninput=e=>{s.sentence=e.target.value;s.selected=Math.max(0,tokenize(s.sentence).length-1);syncAttention()};
  $('earlier').onchange=e=>{s.edit=Number(e.target.value);attentionOutput()};
  $('replacement').oninput=e=>{s.replacement=e.target.value;attentionOutput()};
  syncAttention();
}
function syncAttention(){
  const s=attentionDemo,words=tokenize(s.sentence);
  s.selected=Math.max(0,Math.min(s.selected,words.length-1));s.edit=Math.max(0,Math.min(s.edit,s.selected-1));
  $('positions').innerHTML=words.map((t,i)=>'<button type="button" data-i="'+i+'" aria-pressed="'+(i===s.selected)+'" aria-label="Position '+(i+1)+', '+esc(t)+'">'+esc(t)+'</button>').join('');
  $('positions').querySelectorAll('button').forEach(b=>b.onclick=()=>{s.selected=+b.dataset.i;syncAttention();$('positions').children[s.selected].focus()});
  $('earlier').innerHTML=words.slice(0,s.selected).map((t,i)=>'<option value="'+i+'">'+(i+1)+' · '+esc(t)+'</option>').join('');
  $('earlier').value=String(s.edit);$('earlier').disabled=$('replacement').disabled=s.selected===0;
  attentionOutput();
}
function attentionOutput(){
  const s=attentionDemo,words=tokenize(s.sentence),p=s.selected,repl=tokenize(s.replacement);
  $('editHelp').textContent=p===0?'Select a later token to compare an earlier edit.':'Only the text through the selected position can affect its forecast.';
  $('openDecoder').disabled=$('openTrace').disabled=!words.length||(p>0&&repl.length!==1);
  $('trace').hidden=$('openTrace').disabled;
  if(!words.length){$('result').textContent='Type a sentence to inspect its predictions.';return}
  if(p>0&&repl.length!==1){$('result').textContent='Enter one replacement token to compare the forecasts.';return}
  const edited=words.slice();if(p>0)edited[s.edit]=repl[0];
  const before=attend(words,p),after=attend(edited,p);
  showTrace(before,after);
  const pct=x=>x>0.9995?"&gt;99.9%":x<0.0005?"&lt;0.1%":(100*x).toFixed(1)+'%';
  const ranking=after.probs.map((_,i)=>i).sort((a,b)=>Math.max(before.probs[b],after.probs[b])-Math.max(before.probs[a],after.probs[a])).slice(0,4);
  const table=(label,rows)=>'<h3>'+label+'</h3><table class="compare"><thead><tr><th>Token</th><th>Original</th><th>Edited</th></tr></thead><tbody>'+rows.join('')+'</tbody></table>';
  const row=(label,a,b)=>'<tr><th>'+label+'</th><td>'+pct(a)+'</td><td>'+pct(b)+'</td></tr>';
  const top=x=>head.vocab[1+x.indexOf(Math.max(...x))];
  const unknown=[...new Set([...words.slice(0,p+1),...edited.slice(0,p+1)].filter(w=>!head.vocab.includes(w)))];
  $('result').innerHTML='<p class="meta">PREDICTING AFTER POSITION '+(p+1)+'</p><p class="generated">'+esc(top(before.probs))+' <span aria-label="changes to">→</span> '+esc(top(after.probs))+'</p>'+table('Next-token probabilities',ranking.map(i=>row(esc(head.vocab[i+1]),before.probs[i],after.probs[i])))+table('Attention to each visible position',words.slice(0,p+1).map((t,i)=>row((i+1)+' · '+esc(t)+(t!==edited[i]?' → '+esc(edited[i]):''),before.weights[i],after.weights[i])))+'<p class="note">Each attention percentage controls how much of that position’s value vector enters the mixture. Swapping the word can change its value even when its percentage stays similar.</p>'+(unknown.length?'<p class="note">Outside the vocabulary: '+unknown.map(esc).join(', ')+'.</p>':'');
  if ($('experiments').dataset.guidedLab === 'attention') {
    const heading = $('result').querySelectorAll('h3')[1];
    const table = heading.nextElementSibling;
    const note = table.nextElementSibling;
    const details = document.createElement('details');
    details.innerHTML = '<summary>Optional · Inspect the attention weights</summary>';
    heading.replaceWith(details);
    details.append(table, note);
  }

}
