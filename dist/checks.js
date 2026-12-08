const checkAfter = [5, 8, 8], checkContinue = ['./#learn/training-data', './#learn/attention/decoder-step', 'capstone.html'];
const get=id=>document.getElementById(id),key='llm-lab-checks-v1';
let records={};try{records=JSON.parse(localStorage.getItem(key))||{}}catch{}
function persist(){try{localStorage.setItem(key,JSON.stringify(records))}catch{}}
function menu(){
  get('checkMenu').innerHTML=checks.map((c,i)=>'<a class="checkTile" href="#'+(i+1)+'"><small>After Module '+checkAfter[i]+'</small><strong>'+c.title+'</strong><span>'+c.cases.length+' scenarios</span></a>').join('')+'<a class="checkTile" href="capstone.html?final=1"><small>After the capstone</small><strong>Final challenge</strong><span>Train and defend a checkpoint</span></a>';
}
function renderCheck(){
  menu();
  const id=Number(location.hash.slice(1)),check=checks[id-1],panel=get('checkPanel');
  if(!check){panel.innerHTML='<h2>Choose a check above</h2><p>Answers, confidence, and retry scores are saved in this browser. You can open any experiment without completing a check.</p>';return}
  const rec=records[id]??={answers:[],history:[],cursor:0};
  const total=2*check.cases.length;
  if(rec.cursor>=total){
    const correct=rec.answers.filter(a=>a.pick===0).length;
    const review=check.cases.map(([name,lab],i)=>{
      const pair=rec.answers.slice(i*2,i*2+2);
      const msg=pair.some(a=>a.pick!==0&&a.conf==='sure')?'Revisit a confident miss':pair.some(a=>a.pick!==0)?'Practice again':pair.some(a=>a.conf==='guess')?'Verify a correct guess':'Both predictions correct';
      return '<li>'+msg+' · <a href="./#'+lab+'">'+name+'</a></li>';
    }).join('');
    panel.innerHTML='<div class="eyebrow">CHECK COMPLETE</div><h2>'+correct+' of '+total+' predictions correct</h2><p>Confidence is recorded separately from correctness.</p><ul>'+review+'</ul><p>Previous completed scores: '+(rec.history.length?rec.history.map(x=>x+'/'+total).join(', '):'none yet')+'.</p><button class="btn" id="retry">Retry this check</button> <a href="'+checkContinue[id-1]+'">Continue the learning path</a>';
    get('retry').onclick=()=>{rec.history.push(correct);rec.answers=[];rec.cursor=0;persist();renderCheck()};return;
  }
  const pos=rec.cursor,idx=Math.floor(pos/2),phase=pos%2,item=check.cases[idx],q=item[2+phase],saved=rec.answers[pos];
  const shift=(id+pos+rec.history.length)%3;
  const options=[0,1,2].map(i=>(i+shift)%3);
  const experiment='<a href="./?check='+id+'#'+item[1]+'">Try it in the lab</a>';
  panel.innerHTML='<div class="eyebrow">SCENARIO '+(idx+1)+' OF '+check.cases.length+' · '+(phase?'CHANGE ONE CONDITION':'PREDICT')+'</div><h2>'+item[0]+'</h2><form id="answerForm"><fieldset class="quizOptions"><legend>'+q[0]+'</legend>'+options.map(i=>'<label><input required type="radio" name="pick" value="'+i+'"> '+q[i+1]+'</label>').join('')+'</fieldset><fieldset class="quizOptions"><legend>How confident are you?</legend><label><input type="radio" required name="confidence" value="sure"> I’m confident</label><label><input required type="radio" name="confidence" value="guess"> I’m guessing</label></fieldset><button class="btn" type="submit">Commit prediction</button></form><div id="feedback" aria-live="polite"></div>';
  const form=get('answerForm');
  if(saved){
    form.elements.pick.value=String(saved.pick);form.elements.confidence.value=saved.conf;
    form.querySelectorAll('fieldset').forEach(x=>x.disabled=true);form.querySelector('button').hidden=true;
    get('feedback').innerHTML='<h3>'+(saved.pick===0?'Correct prediction':'Look at what changed')+'</h3><p><strong>'+q[1]+'.</strong> '+q[4]+'</p>'+experiment+' <button class="btn secondary" id="next">'+(phase?(pos===total-1?'See results':'Next scenario'):'Try the changed condition')+'</button>';
    get('next').onclick=()=>{rec.cursor++;persist();renderCheck();panel.scrollIntoView({block:'start'})};
  }else form.onsubmit=e=>{e.preventDefault();rec.answers[pos]={pick:Number(form.elements.pick.value),conf:form.elements.confidence.value};persist();renderCheck()};
}
window.addEventListener('hashchange',renderCheck);renderCheck();
