const storageKey='llm-lab-learning-path-v1';
let notebook={};try{notebook=JSON.parse(localStorage.getItem(storageKey))||{}}catch{}
function save(){try{localStorage.setItem(storageKey,JSON.stringify(notebook))}catch{}}
function renderLesson(){
  const raw=Number(location.hash.slice(1)),n=Number.isInteger(raw)&&raw>=1&&raw<=6?raw:1;
  const {question, explanation, example, tasks, reflect, answer, next} = lessons[n-1];
  const entry=notebook[n]??={};
  document.getElementById('lessons').innerHTML=lessons.map(({title:t},i)=>'<a href="#'+(i+1)+'" aria-current="'+(i===n-1?'step':'false')+'"><span>'+String(i+1).padStart(2,'0')+'</span>'+t+(notebook[i+1]?.done?' ✓':'')+'</a>').join('');
  document.getElementById('lesson').innerHTML='<div class="eyebrow">LESSON '+n+' OF 6</div><h2>'+question+'</h2><p>'+explanation+'</p><p>'+example+'</p><h3>Try it in the lab</h3><ol>'+tasks.map(([slug,label,action])=>'<li><a href="'+(slug==='capstone'?'capstone.html':'./?lesson='+n+'#'+slug)+'">'+label+'</a><p>'+action+'</p></li>').join('')+'</ol><label for="reflection">'+reflect+'</label><textarea id="reflection" rows="2" placeholder="Your observation (saved in this browser)"></textarea><details><summary>Compare your reasoning</summary><p>'+answer+'</p></details>'+(next?'<p class="lessonTransition">'+next+'</p>':'')+'<button class="btn" id="finish">'+(n<6?'Mark complete and continue':'Mark path complete')+'</button><p role="status" id="completion"></p>';
  const assessments={2:['checks.html#1','Check your understanding of tokens and loss'],4:['checks.html#2','Check your understanding of generalization and context'],5:['checks.html#3','Check your understanding of gradients and order'],6:['capstone.html?final=1','Take the final challenge']};
  if(assessments[n]){
    const [url,label]=assessments[n];document.getElementById('finish').insertAdjacentHTML('afterend',' <a class="checkLink" href="'+url+'">'+label+'</a>');
  }
  const note=document.getElementById('reflection');note.value=entry.note||'';note.oninput=()=>{entry.note=note.value;save()};
  document.getElementById('finish').onclick=()=>{entry.done=true;save();if(n<6)location.hash=n+1;else{renderLesson();document.getElementById('completion').textContent='Final lesson complete. You can revisit any experiment.'}};
}
function openLesson() {
  renderLesson();
  if (location.hash) document.getElementById('lesson').focus();
}
window.addEventListener('hashchange', openLesson);
openLesson();
