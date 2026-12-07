const lessons=[
 ['Turn text into a task','Where does the answer come from?','Read “the moon rises” from left to right. Before revealing “rises”, ask what the input and the target would be. The same text supplies both sides of the training example.',
  [['tokenize','Edit the practice text','Replace one occurrence of moon with sun. Check which token IDs repeat.'],['pairs','Build the training pairs','Move the position slider. Find the first example that crosses from one sentence to another, if there is one.']],
  'Why does the last token of a line have no next-token target in this exercise?','The lab ends a sequence at each line break. A target exists only where another token follows in that line.'],
 ['Teach one prediction','What changes when the model guesses wrong?','Start with an untrained model and five equally likely tokens. Predict what happens to the score for rises, and to the score for glows, when rises is the target.',
  [['training-step','Replay one gradient step','Use moon → rises. Try rates 0, 0.60, and 1.20 from the same starting weights.'],['generate','Sample a continuation','Train the bigram first, then compare the probability bars and sampled tokens at two temperatures.']],
  'Why can a probability move even when the most likely word stays the same?','Softmax assigns mass to every candidate. Scores can move enough to redistribute probability without changing which score is largest.'],
 ['Run a controlled experiment','Would more training help on unfamiliar text?','Predict whether repeating a counterexample will make the model more or less confident about the original continuation. Keep the other settings fixed.',
  [['training-data','Change the data','Compare zero, one, and four copies of the counterexample. Inspect both evaluation loss and overlap.'],['checkpoints','Choose a stopping point','Train 40 epochs. Keep a checkpoint using validation loss and compare two individual predictions.']],
  'If training loss keeps falling, what evidence would make you keep an earlier checkpoint?','A lower validation loss at the earlier checkpoint suggests the extra fitting is hurting predictions on the validation distribution. Check which examples drive the difference.'],
 ['Discover why context matters','How can the same final word lead to two forecasts?','Compare “the dog near the gate” with “the cat near the gate”. A bigram uses the same gate row both times. Guess where their representations first diverge at that position.',
  [['attention','Trace the attention head','Inspect gate. Swap dog for cat, then compare the attention weights and value vectors.'],['layers','Follow gate through the decoder','Compare Original and Edited at the input, then at the first attention update.']],
  'Which operation first lets an earlier animal change the state at gate?','The first attention operation mixes information from earlier positions into the gate state. Its initial word and position embeddings are identical across the two prefixes.'],
 ['Follow the training signal','How does one example teach the transformer?','Choose a surprising target. Predict which direction its logit should move, then follow the loss gradient back to the learned weights.',
  [['decoder-step','Backpropagate one example','Use purrs for the dog prefix. Inspect the gradients and apply one update.'],['mini-batch','Combine two examples','Find a weight where the gradients have opposite signs.'],['training-order','Reverse their order','Keep the examples fixed. See whether the top token changes at rates 0.001 and 0.010.']],
  'Why can A then B give a different prediction from B then A?','The first update changes the weights used to calculate the second gradient. A mini-batch evaluates both gradients at the starting weights.'],
 ['Take responsibility for a run','Which trained checkpoint would you keep?','Start two decoders from the same random weights. Predict which learning rate will work better on a fixed token budget. Use validation evidence to select one model and checkpoint before revealing its test result.',
  [['capstone','Train, select, and test','Watch the dog and cat forecasts across checkpoints. Record your reason, reveal the held-out score, and generate a continuation.']],
  'What evidence supports your checkpoint choice, and what remains uncertain?','Look for consistent training progress, validation loss, and plausible probe behavior. A small synthetic test split gives limited evidence about generalization to other language.']
];
const storageKey='llm-lab-learning-path-v1';
let notebook={};try{notebook=JSON.parse(localStorage.getItem(storageKey))||{}}catch{}
function save(){try{localStorage.setItem(storageKey,JSON.stringify(notebook))}catch{}}
function renderLesson(){
  const raw=Number(location.hash.slice(1)),n=Number.isInteger(raw)&&raw>=1&&raw<=6?raw:1;
  const [title,question,lead,tasks,reflect,explain]=lessons[n-1];
  const entry=notebook[n]??={};
  document.getElementById('lessons').innerHTML=lessons.map(([t],i)=>'<a href="#'+(i+1)+'" aria-current="'+(i===n-1?'step':'false')+'"><span>'+String(i+1).padStart(2,'0')+'</span>'+t+(notebook[i+1]?.done?' ✓':'')+'</a>').join('');
  document.getElementById('lesson').innerHTML='<div class="eyebrow">LESSON '+n+' OF 6</div><h2>'+question+'</h2><p>'+lead+'</p><ol>'+tasks.map(([slug,label,action])=>'<li><a href="'+(slug==='capstone'?'capstone.html':'./?lesson='+n+'#'+slug)+'">'+label+'</a><p>'+action+'</p></li>').join('')+'</ol><label for="reflection">'+reflect+'</label><textarea id="reflection" rows="2" placeholder="Your observation (saved in this browser)"></textarea><details><summary>Compare your reasoning</summary><p>'+explain+'</p></details><button class="btn" id="finish">'+(n<6?'Mark complete and continue':'Mark path complete')+'</button><p role="status" id="completion"></p>';
  const assessments={2:['checks.html#1','Check your understanding of tokens and loss'],4:['checks.html#2','Check your understanding of generalization and context'],5:['checks.html#3','Check your understanding of gradients and order'],6:['capstone.html?final=1','Take the final challenge']};
  if(assessments[n]){
    const [url,label]=assessments[n];document.getElementById('finish').insertAdjacentHTML('afterend',' <a class="checkLink" href="'+url+'">'+label+'</a>');
  }
  const note=document.getElementById('reflection');note.value=entry.note||'';note.oninput=()=>{entry.note=note.value;save()};
  document.getElementById('finish').onclick=()=>{entry.done=true;save();if(n<6)location.hash=n+1;else{renderLesson();document.getElementById('completion').textContent='Final lesson complete. You can revisit any experiment.'}};
}
window.addEventListener('hashchange',renderLesson);renderLesson();
