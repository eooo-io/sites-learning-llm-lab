const $=id=>document.getElementById(id);
const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const seed="the moon rises\nthe sun glows\nthe moon rises\nthe sun glows";
let corpus=seed,model=makeModel(seed),stage=0,lambda=0,temp=1,prompt="the",sample=[],context=0;
record(model);
const modules=[
 ['Tokenize','Turn text into tokens','In “the moon rises”, this tokenizer makes three pieces: “the”, “moon”, and “rises”. Each piece is a token. Its ID lets the model look it up again wherever it appears.','Token stream','Production tokenizers usually learn a vocabulary of subword pieces in advance. Here, IDs follow first appearance in your corpus and can change when you edit it.','<path d="M7 4H3v16h4m10-16h4v16h-4M9 9h6m-6 6h6"/>'],
 ['Build pairs','Make a prediction task','Read one line from left to right. Each token is the input for a guess about its neighbor. In “the moon rises”, the input “moon” has the target “rises”. Move the slider to inspect a pair.','Training example','A causal transformer can use all earlier tokens within its context window. Attention mixes information from those positions. This bigram model uses only the immediately preceding token.','<path d="M3 7h7v7H3zm11 3h7v7h-7zM10 11h4"/>'],
 ['Train','Watch a model learn','One epoch takes the model through the practice pairs once. The two curves measure average surprise (loss) on those pairs and on sentences set aside for comparison. Lower loss means the model gave the observed words higher probabilities on average.','Learning curves','Large models update embeddings, attention layers and other weights through backpropagation. This lab updates a single table of scores using the gradient of next-token cross-entropy. The L2 control penalizes large scores.','<path d="M3 3v17h18M6 8l4 5 4-2 5 5"/>'],
 ['Generate','Sample the next token','The bars show the chance of drawing each next token. Sampling draws one and uses it as the clue for the following draw. Lower temperature favors high-scoring words more strongly.','Next-token forecast','Generation uses learned parameters without updating them. Temperature rescales the scores before sampling. At epoch zero every score is equal, so temperature has no effect yet.','<path d="m4 6 6 6-6 6m8 0h8"/>'],
 ['Attention','Change the context','A bigram sees only “gate” at the end of both sentences. This trained attention head can also use the animal earlier in the sentence. Compare the next-word forecasts when “dog” changes to “cat”.','Context comparison','This separate pretrained miniature uses one causal self-attention head. Full transformers stack many heads and layers with residual connections and feed-forward networks. The bigram training controls in the other modules operate on a different model.','<path d="M4 5l15 7L4 19m0-7h15"/><circle cx="19" cy="12" r="2"/>'],
 ['One training step','Follow one weight update','Read the forecast for the selected input. The target is the word that actually followed. An update adjusts the scores to give that word a larger share of the probability. The learning rate sets the step size. Try zero to see what happens when the scores stay fixed.','Score update','This is one-example stochastic gradient descent on a bigram score row. A decoder uses the same next-token loss, then backpropagates its gradient through the output projection and the hidden layers.','<path d="M3 18h18M4 14l5-6 5 3 6-7m-5 0h5v5"/>'],
 ['Change the training data','Change the training data','Give one model a counterexample. Increase its frequency and watch how the next-token probabilities change. Set copies to zero for a control run.','Corpus comparison','Training examples contribute gradients. Repeating a sentence gives its token pairs more influence in the training objective. A bigram model updates separate rows for each preceding token. Transformers share parameters across positions, so a change can affect a broader range of contexts.','<path d="M3 5h12M3 10h12M3 15h7m8-4v9m-4-4h8"/>'],
 ['Find the best checkpoint','Find the best checkpoint','Train beyond the validation minimum, then scrub back. Choose the epoch you would keep and inspect which next-token predictions gained or lost probability.','Checkpoint history','During training, a checkpoint saves the model state. Validation loss can guide early stopping or checkpoint selection. A separate test set is needed to estimate performance after choosing a checkpoint. This small example saves every score row after each epoch.','<path d="M3 4v16h18M5 8l5 6 4-3 6 3m-9-11v15"/>']
];
const names=['tokenize','pairs','train','generate','attention','training-step','training-data','checkpoints'];
const moduleOrder=[0,1,5,2,3,6,7,4];
function hint(s){return '<p class="hint">'+s+'</p>'}
function button(id,text,secondary=false){return '<button id="'+id+'" class="btn '+(secondary?'secondary':'')+'">'+text+'</button>'}
function initialize(){model=makeModel(corpus);record(model);sample=[];context=0;if(!model.ids.has(prompt))prompt=model.vocab[0]||'';}
function render(lab = names[stage]){
 const [name,title,intro,scope,bridge]=modules[stage];
 $('nav').innerHTML=moduleOrder.map(i=>{const [n,,,,,icon]=modules[i];return '<button aria-current="'+(i===stage)+'" data-stage="'+i+'"><svg aria-hidden="true" viewBox="0 0 24 24">'+icon+'</svg>'+n+'</button>'}).join('');
 $('nav').querySelectorAll('button').forEach(b=>b.onclick=()=>{location.hash=names[+b.dataset.stage]});
 $('step').textContent='MODULE 0'+(moduleOrder.indexOf(stage)+1)+' / 08';$('title').textContent=title;$('intro').textContent=intro;$('scope').textContent=scope.toUpperCase();$('bridge').textContent=bridge;
 $('trace').hidden=true;
 const c=$('controls');
 if(stage===7){setupCheckpoints();return}
 if(stage===6){setupDataExperiment();return}
 if(stage===5){
   const backward=lab === 'decoder-step';
   const batch=lab === 'mini-batch';
   const order=lab === 'training-order';
   if(order){
     $('title').textContent='Does training order change the prediction?';
     $('intro').textContent='Use the same two examples and starting weights. Compare one averaged update with two sequential steps, then reverse their order.';
     $('scope').textContent='TRAINING ORDER';
     $('bridge').textContent='In sequential SGD, the second gradient depends on the weights left by the first update. A mini-batch evaluates both gradients at the same weights and averages them. A then B and B then A isolate the effect of example order because their step counts and rates match.';
     setupOrderLab();
   }else if(batch){
     $('title').textContent='Average two decoder gradients';
     $('intro').textContent='Pick two labeled examples. Inspect their pulls on the same weight, then compare the next-token forecast after three alternative updates.';
     $('scope').textContent='MINI-BATCH COMPARISON';
     $('bridge').textContent='For a mean batch loss, the gradient is the average of the example gradients evaluated at identical weights. The decoder averages every parameter gradient before taking a single SGD step. Probabilities are then recomputed from the updated model.';
     setupMiniBatch();
   }else if(backward){
     $('title').textContent='Backpropagate one decoder update';
     $('intro').textContent='Choose a training target, trace its gradient from the loss back to the embeddings, and run the same prefix through the updated decoder.';
     $('scope').textContent='DECODER GRADIENT';
     $('bridge').textContent='The same chain rule scales to deeper transformers. This lab updates all learned matrices with one example and plain gradient descent. Large training runs typically aggregate gradients across batches and use an adaptive optimizer.';
     setupBackwardLab();
   }else setupTrainingStep();
   if (!courseRoute(location.hash)) c.insertAdjacentHTML('afterbegin','<div class="modelchoice"><a href="#training-step" aria-current="'+(!backward&&!batch&&!order)+'">Bigram scores</a><a href="#decoder-step" aria-current="'+backward+'">Tiny decoder</a><a href="#mini-batch" aria-current="'+batch+'">Mini-batch</a><a href="#training-order" aria-current="'+order+'">Training order</a></div>');
   return
 }
 if(stage===4){setupAttention();return}
 if(stage===0){
 c.innerHTML='<label for="corpus">Practice text · one sentence per line</label><textarea maxlength="400" rows="4" id="corpus"></textarea>'+button('restore','Restore example',true)+hint('Try replacing “moon” with “sun”. Editing the corpus starts a fresh model.');
 $('corpus').value=corpus;$('corpus').oninput=e=>{corpus=e.target.value;initialize();output()};$('restore').onclick=()=>{corpus=seed;initialize();render()};
 }else if(stage===1){
 c.innerHTML='<label for="example">Example <span id="pairnum"></span></label><input id="example" type="range" min="0" max="'+Math.max(0,model.train.length-1)+'" value="'+context+'">'+hint('Slide one position forward. Sentence boundaries end the sequence.');
 if (courseRoute(location.hash)) {
   c.insertAdjacentHTML('afterbegin','<div id="pairWalk"></div>'+button('pairMove','Move one word'));
   $('pairMove').onclick = () => {
     if (context < model.train.length - 1) context++;
     $('example').value = context;
     output();
   };
 }
 $('example').oninput=e=>{context=+e.target.value;output()};
 }else if(stage===2){
 const guidedTrain = courseRoute(location.hash)?.module.slug === 'train';
 c.innerHTML=(guidedTrain ? button('one','Train 1 epoch')+'<details><summary>Optional · Try L2 regularization</summary><p>This form of regularization adds a penalty for large scores. Try 25 epochs with L2 off, reset, then compare with L2 at 0.20.</p>' : '')+'<label for="reg">L2 regularization · <span id="strength"></span></label><input type="range" id="reg" min="0" max="0.5" step="0.05" value="'+lambda+'">'+(guidedTrain?'':button('one','Train 1 epoch'))+button('many','Train 25 epochs')+button('reset','Reset weights',true)+(guidedTrain?'</details>':hint('With the example corpus, train 25 epochs. Reset, increase L2 to 0.20, and repeat. Which run assigns more probability to unfamiliar continuations?'));
 $('reg').oninput=e=>{lambda=+e.target.value;output()};$('one').onclick=()=>train(1);$('many').onclick=()=>train(25);$('reset').onclick=()=>{initialize();output()};
 }else{
 const guidedDraw = !!courseRoute(location.hash);
 c.innerHTML='<label for="start">Starting token</label><select id="start">'+model.vocab.map(t=>'<option '+(prompt===t?'selected':'')+'>'+esc(t)+'</option>').join('')+'</select>'+ (guidedDraw ? button('draw','Sample a token')+'<details><summary>Optional · Try a different temperature or restart</summary><p>Lower temperature favors higher-scoring words more strongly.</p>' : '') +'<label for="temp">Temperature · <span id="tval"></span></label><input id="temp" type="range" min=".2" max="2" step=".1" value="'+temp+'">'+(guidedDraw?'':button('draw','Sample a token'))+button('clear','Restart sequence',true)+hint(model.epoch === 0 ? 'At epoch zero every token is equally likely. <a href="'+(courseRoute(location.hash) ? pathHref('train') : '#train')+'">Train for one epoch</a>, then return to Generate to sample from the learned scores.' : 'Try a low temperature, then raise it and compare the forecast for the same starting token.')+(guidedDraw?'</details>':'');
 if (guidedDraw) { const extra = c.querySelector('details'); extra.append($('clear')); }
 $('start').onchange=e=>{prompt=e.target.value;sample=[];output()};$('temp').oninput=e=>{temp=+e.target.value;output()};$('clear').onclick=()=>{sample=[];output()};$('draw').onclick=()=>{if(!model.vocab.length)return;let r=Math.random();const p=forecast();let i=p.findIndex(v=>(r-=v)<=0);sample.push(model.vocab[i<0?p.length-1:i]);output()};
 }
 output();
}
function train(n){if(!model.train.length)return;for(let i=0;i<n;i++){update(model,lambda);record(model)}output()}
function forecast(){return distribution(model.logits[model.ids.get(sample.at(-1)||prompt)],temp)}
function chart(){
 const history=model.history, max=Math.max(1,...history.flatMap(row=>row.filter(v=>v!==null)));
 const coords=i=>history.map((v,j)=>((4+292*j/Math.max(1,history.length-1)).toFixed(2))+','+(119-112*v[i]/max).toFixed(2)).join(' ');
 return '<svg class="plot" role="img" aria-label="Loss versus epochs. Lower is better." viewBox="0 0 300 125" preserveAspectRatio="none"><path d="M4 7v112h292M4 63h292" fill="none" stroke="var(--eooo-dark-border)"/>'+[0,1].filter(i=>history[0][i]!==null).map(i=>'<polyline fill="none" stroke="'+(i?'var(--eooo-signal)':'var(--eooo-paper)')+'" stroke-width="2.6" '+(i?'stroke-dasharray="5 3"':'')+' points="'+coords(i)+'"/>').join('')+'</svg>';
}
function drawPairWalk() {
  const panel = $('pairWalk');
  if (!panel) return;
  let index = context;
  $('pairMove').disabled = context >= model.train.length - 1;
  for (const [lineNumber, line] of corpus.split('\n').entries()) {
    const words = tokenize(line);
    if (index >= words.length - 1) {
      index -= Math.max(0, words.length - 1);
      continue;
    }
    if (panel.dataset.line !== String(lineNumber)) {
      panel.dataset.line = lineNumber;
      panel.innerHTML = '<div class="wordTrack"><div class="wordRoles"><span>Input</span><span>Target</span></div>' +
        words.map(word => '<b>'+esc(word)+'</b>').join('') + '</div>';
    }
    panel.querySelector('.wordRoles').style.transform = 'translateX('+index*50+'%)';
    const cell = panel.querySelectorAll('b')[index];
    panel.scrollLeft = Math.max(0, cell.offsetLeft - panel.clientWidth / 4);
    $('pairMove').textContent = index === words.length - 2 && context < model.train.length - 1 ? 'Next sentence' : 'Move one word';
    return;
  }
  panel.textContent = '';
}
function output(){
 const m=model,out=$('result'),chip=(t,id)=>'<span class="chip">'+esc(t)+'<small>ID '+id+'</small></span>';
 if(stage===0){const tokens=tokenize(corpus);
 out.innerHTML='<div class="tokens">'+tokens.slice(0,32).map(t=>chip(t,m.ids.get(t))).join('')+'</div><div class="meta">'+tokens.length+' TOKENS &nbsp;/&nbsp; '+m.vocab.length+' UNIQUE</div><p class="note">'+(tokens.length>32?'Showing the first 32 tokens. ':tokens.length?'':'Type some text to see its tokens. ')+'The ID identifies the token. Its numerical size carries no meaning.</p>';}
 if(stage===1){drawPairWalk();const pair=m.train[context];$('pairnum').textContent=pair?(context+1)+' of '+m.train.length:'0';out.innerHTML=pair?'<p class="meta">INPUT TOKEN</p>'+chip(m.vocab[pair[0]],pair[0])+'<p class="meta">NEXT-TOKEN TARGET</p>'+chip(m.vocab[pair[1]],pair[1])+'<p class="note">Training rewards the model for assigning more probability to “'+esc(m.vocab[pair[1]])+'” after “'+esc(m.vocab[pair[0]])+'”.</p>':'Add two tokens on the same line in Tokenize.';}
 if(stage===2){$('strength').textContent=lambda.toFixed(2);const last=m.history.at(-1),fmt=v=>v===null?'N/A':v.toFixed(3);
 out.innerHTML='<p class="meta">EPOCH '+m.epoch+' · LOSS IN NATS</p>'+chart()+'<span class="curvekey">━━ Practice &nbsp; '+fmt(last[0])+'</span><span class="curvekey">┄┄ Held-out &nbsp; '+fmt(last[1])+'</span><p class="note">Held-out text: “the moon glows” and “the sun rises”. Scoring '+m.valid.length+' of 4 pairs with known tokens.</p>'+(m.train.length?'':'<p>Add a line with at least two tokens to train.</p>');}
 if(stage===3){if(courseRoute(location.hash)) $('intro').textContent = model.epoch ? 'Your model has trained for '+model.epoch+' '+(model.epoch===1?'epoch':'epochs')+'. The bars show its next-token chances after “'+(sample.at(-1)||prompt)+'”.' : 'Your model is at epoch zero. Train it in Module 4 to bring its learned chances here.'; $('tval').textContent=temp.toFixed(1);if(!m.vocab.length){out.textContent='Add practice text in Tokenize to start.';return}
 const ranked=forecast().map((p,i)=>[p,m.vocab[i]]).sort((a,b)=>b[0]-a[0]);
 out.innerHTML='<p class="generated">'+[prompt,...sample].map(esc).join(' ')+'</p><p class="meta">AFTER “'+esc(sample.at(-1)||prompt)+'” · EPOCH '+m.epoch+'</p>'+ranked.slice(0,6).map(([p,t])=>'<div class="pair"><span>'+esc(t)+'</span><span>'+(100*p).toFixed(1)+'%</span></div><div class="track"><i style="width:'+100*p+'%"></i></div>').join('')+(ranked.length>6?'<div class="meta">TOP 6 TOKENS SHOWN</div>':'');}
}
function drawArt(){
 const canvas=$('art'),w=canvas.clientWidth,h=canvas.clientHeight,dpr=devicePixelRatio||1;if(!w||!h)return;canvas.width=w*dpr;canvas.height=h*dpr;
 const g=canvas.getContext('2d');g.scale(dpr,dpr);const color=name=>getComputedStyle(document.documentElement).getPropertyValue(name).trim();
 // An engraved mesh narrows at the readout, with a single highlighted signal path.
 for(let k=0;k<46;k++){const angle=k/46*2*Math.PI;g.beginPath();
 for(let j=0;j<=160;j++){const t=j/160,phase=angle+t*6.4,spread=Math.sin(Math.PI*(t+.03)*.94)**.65;
 const x=w*(.035+.93*t)+Math.cos(phase)*w*.045*spread;
 const y=h*(.52+.24*Math.sin(t*6.3-.8)+.29*spread*Math.sin(phase)*(1+.24*Math.cos(t*9)));
 if(!j)g.moveTo(x,y);else g.lineTo(x,y);}
 g.strokeStyle=k===10||k===11?color('--eooo-primary'):color('--eooo-secondary');g.globalAlpha=k===10||k===11?1:.42;g.lineWidth=k===10?2.3:.85;g.stroke();}
 g.globalAlpha=1;
}
window.addEventListener('themechange', drawArt);
function route(lab, guided) {
  const layers = lab === 'layers';
  $('experiments').dataset.guidedLab = guided ? lab : '';
  if (guided && (lab === 'attention' || layers)) {
    Object.assign(attentionDemo, { sentence: 'the dog near the gate', selected: 4, edit: 1, replacement: layers ? 'cat' : 'dog' });
  }
  const base = layers ? 'attention' : ['decoder-step', 'mini-batch', 'training-order'].includes(lab) ? 'training-step' : lab;
  stage = Math.max(0, names.indexOf(base));
  render(lab);
  if (guided && ['tokenize','pairs','generate','training-data','checkpoints'].includes(lab)) {
    if (lab !== 'generate') $('intro').textContent = lab === 'training-data' ? 'Two fresh models start from the same weights and use your practice text. Each change reruns both so you can compare them.' : '';
    if (lab === 'tokenize') $('controls').querySelector('.hint').textContent = 'One line per sentence. Restore example brings back the original text.';
    if (lab === 'pairs') $('controls').querySelector('.hint').textContent = 'Each line ends its own sequence. Moving this slider only inspects the text.';
  }
  if (guided && lab === 'training-step') {
    $('title').textContent = 'Try one update';
    $('intro').textContent = 'Use the word that actually followed as the answer for this example.';
  }
  if (guided && lab === 'train') $('intro').textContent = 'The Practice line measures the examples the model learns from. Compare its value before and after one pass.';
  if (guided && lab === 'attention') {
    $('intro').textContent = 'Both sentences end at “gate”. Keep that position selected as you change the earlier word.';
    $('openDecoder').hidden = $('openTrace').hidden = true;
  }
  if (layers && guided) $('trace').querySelector('.fullModel').open = true;
  else if (layers) $('openDecoder').click();
}
const params = new URLSearchParams(location.search);
const guideLesson = Number(params.get('lesson'));
const activeLesson = lessons[guideLesson - 1];
const returnCheck = Number(params.get('check'));
if (Number.isInteger(returnCheck) && returnCheck >= 1 && returnCheck <= 3) {
  const a = document.createElement('a');
  a.className = 'returnLesson';
  a.href = 'checks.html#' + returnCheck;
  a.textContent = 'Return to your knowledge check';
  document.querySelector('.sectionhead').before(a);
}
$('guidedTask').tabIndex = -1;
let lastRoute = null;
function showView() {
  const hash = location.hash;
  const guided = courseRoute(hash);
  const slug = hash.slice(1);
  const home = !guided && !activeLesson && (!hash || hash === '#course' || hash.startsWith('#learn/'));
  const lab = guided?.task[0] ?? (slug === 'experiments' ? names[stage] : slug);
  document.querySelector('.hero').hidden = !home;
  document.querySelector('.learningRoute').hidden = !home;
  $('experiments').hidden = home;
  $('moduleLesson').hidden = !guided;
  $('moduleFinish').hidden = !guided;
  $('guidedTask').hidden = true;
  $('guidedNext').hidden = true;
  $('benchGloss').hidden = !!guided;
  $('nav').hidden = !!guided;
  document.querySelector('#experiments .sectionhead').hidden = !!guided;
  $('step').hidden = !!guided;
  document.title = guided ? moduleLabel(guided.index) + ' · ' + guided.module.title + ' · LLM Lab' : (home ? 'LLM Lab · Guided course' : 'Experiment bench · LLM Lab');

  if (home) {
    renderOutline();
    if (hash === '#course') $('course').scrollIntoView({ behavior: 'instant' });
    else if (lastRoute) window.scrollTo({ top: 0, behavior: 'instant' });
  } else {
    route(lab, guided);
    if (guided) {
      // Keep substep and cross-module links in the guided view. The bench uses
      // the same controls with its original, independently bookmarkable URLs.
      $('controls').querySelectorAll('a[href^="#"]').forEach(link => {
        const id = link.getAttribute('href').slice(1);
        const owner = guided.module.tasks.some(task => task[0] === id)
          ? guided.module : coursePath.find(module => module.slug === id);
        if (owner) link.href = pathHref(owner.slug, id);
      });
      const focus = lastRoute === guided.module.slug ? 'task' : 'module';
      renderModule(guided, focus);
    } else if (activeLesson) {
      const index = activeLesson.tasks.findIndex(task => task[0] === lab);
      const current = activeLesson.tasks[index];
      const next = activeLesson.tasks[index + 1];
      const back = 'guide.html#' + guideLesson;
      const panel = $('guidedTask');
      panel.hidden = false;
      panel.innerHTML = '<a href="' + back + '">Lesson ' + guideLesson + ' · ' + activeLesson.title + '</a>';
      if (current) panel.innerHTML += '<h2>' + current[1] + '</h2><p>' + current[2] + '</p>';
      const footer = $('guidedNext');
      footer.hidden = false;
      footer.innerHTML = next && current
        ? '<a class="lessonStart" href="#' + next[0] + '">Next experiment · ' + next[1] + '</a>'
        : '<a class="lessonStart" href="' + back + '">Return to the lesson reflection</a>';
      if (lab !== 'layers') panel.focus();
    } else if (lastRoute === null || lastRoute !== 'bench' || slug === 'experiments') {
      $('experiments').scrollIntoView({ behavior: 'instant' });
    }
  }
  lastRoute = guided?.module.slug ?? (home ? 'home' : 'bench');
}
window.addEventListener('hashchange', showView);
new ResizeObserver(drawArt).observe($('art'));
showView();
