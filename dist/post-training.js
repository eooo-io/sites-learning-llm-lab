const field = id => document.getElementById(id);
const examples = ['the dog near the gate', 'the dog near the barn'];
const freshPrompts = teachingCorpus('balanced').test.map(line => line.slice(0,-2).join(' '));
const labels = ['Example 1', 'Example 2', 'Fresh'];
const verbs = ['sings', 'barks', 'purrs', 'moos'];
let checkpoint;
const percent = p => (100*p).toFixed(2)+'%';

function validModel(model) {
  if (!model || !Array.isArray(model.vocab)) return false;
  const vocabulary = ['<unk>', ...new Set(teachingCorpus('balanced').train.flat())];
  if (model.vocab.length !== vocabulary.length || !vocabulary.every(t => model.vocab.includes(t))
      || model.vocab[0] !== '<unk>') return false;
  const shapes = {embed:[vocabulary.length,8],readout:[8,vocabulary.length-1]};
  for (const b of [0,1]) {
    for (const k of ['q','k','v','o']) shapes[b+k] = [8,8];
    shapes[b+'up'] = [8,16];
    shapes[b+'down'] = [16,8];
  }
  return Object.entries(shapes).every(([key,[rows,cols]]) =>
    Array.isArray(model[key]) && model[key].length === rows &&
    model[key].every(row => Array.isArray(row) && row.length === cols && row.every(Number.isFinite)));
}
function validCheckpoint(c) {
  return c?.version === 1 && [0,1].includes(c.arm) && Number.isInteger(c.epoch) && c.epoch >= 0
    && Number.isInteger(c.seed) && ['balanced','dog-heavy'].includes(c.corpus) && validModel(c.base);
}
function options(id,values) {
  const select = field(id);
  for (const value of values) select.add(new Option(value,value));
}
function addRow(parent, values) {
  const row = parent.insertRow();
  for (const [i,value] of values.entries()) {
    const cell = i ? row.insertCell() : document.createElement('th');
    cell.textContent = value;
    if (!i) { cell.scope='row'; row.append(cell); }
  }
}
function baseline() {
  const word = field('track').value, prompt = field('fresh').value;
  const token = checkpoint.base.vocab.indexOf(word)-1, body = field('baselineRows');
  body.replaceChildren();
  [...examples,prompt].forEach((text,i)=>{
    const probability = courseForecast(checkpoint.base,text.split(' '))[token];
    addRow(body,[labels[i]+' · '+text,percent(probability)]);
  });
  field('predictionQuestion').textContent = 'After training, how will the chance of “'+word+'” change after “'+prompt+'”?';
}
const predictionDescriptions = {up:'a rise of at least 1 point',down:'a fall of at least 1 point',steady:'a change under 1 point'};
function predictionFeedback(adaptation) {
  const p = adaptation?.prediction, feedback = field('predictionFeedback');
  feedback.textContent = '';
  if (!p || !verbs.includes(p.word) || !freshPrompts.includes(p.prompt) ||
      !Object.hasOwn(predictionDescriptions,p.direction)) return;
  const index = checkpoint.base.vocab.indexOf(p.word)-1, prefix = p.prompt.split(' ');
  const before = courseForecast(checkpoint.base,prefix)[index];
  const after = courseForecast(adaptation.model,prefix)[index];
  const delta = 100*(after-before);
  const observed = delta>=1 ? 'up' : delta<=-1 ? 'down' : 'steady';
  feedback.textContent = 'You predicted '+predictionDescriptions[p.direction]+' for “'+p.word+'” after “'+p.prompt+'”. '+
    'The probability went from '+percent(before)+' to '+percent(after)+' ('+(delta>=0?'+':'')+delta.toFixed(2)+
    ' percentage points). '+(observed===p.direction?'Your prediction matched this run.':'This run showed '+predictionDescriptions[observed]+'.');
}
function compare() {
  const adapted = checkpoint.adaptation.model;
  const word = field('track').value, token = checkpoint.base.vocab.indexOf(word)-1;
  const body = field('comparisonRows');
  body.replaceChildren();
  const differences = [];
  for (const [i,prompt] of [...examples,field('fresh').value].entries()) {
    const prefix = prompt.split(' ');
    const before = courseForecast(checkpoint.base,prefix)[token];
    const after = courseForecast(adapted,prefix)[token];
    differences.push((after-before)*100);
    addRow(body,[labels[i]+' · '+prompt,percent(before),percent(after)]);
    [before,after].forEach((value,column) => {
      const rail=document.createElement('div'),bar=document.createElement('i');
      rail.className='chanceBar';rail.setAttribute('aria-hidden','true');
      bar.style.width=percent(value);rail.append(bar);body.lastElementChild.cells[column+1].append(rail);
    });
  }
  const fresh = differences[2];
  field('transfer').textContent = 'On the fresh prompt, the chance of “'+word+'” changed by '+
    (fresh>=0?'+':'')+fresh.toFixed(2)+' percentage points. One fresh prompt tests only this combination.';
}
function clearSample() {
  field('sampleResult').textContent = '';
  field('tracePanel').hidden = true;
  if (!checkpoint?.adaptation) {field('weightResult').textContent=''; return;}
  const model = inferenceModel();
  const index = model.vocab.indexOf(field('track').value)-1;
  field('weightResult').textContent = 'Tracked output weight (feature 1 → '+field('track').value+'): '+model.readout[0][index].toFixed(8)+'.';
}
function display(c) {
  const ready = validCheckpoint(c);
  checkpoint = ready ? c : null;
  field('trainLink').hidden = ready;
  field('workbench').hidden = !ready;
  field('origin').textContent = ready ?
    'Recipe '+['A','B'][c.arm]+', epoch '+c.epoch+' · seed '+c.seed+' · '+c.corpus+' corpus. Both stages below use the weights you selected.' :
    'Lock a checkpoint in the training capstone, or open a run you downloaded earlier.';
  if (!ready) return;
  const a = c.adaptation;
  if (a && !(validModel(a.model) && a.model.vocab.join('|')===c.base.vocab.join('|') &&
      Array.isArray(a.targets) && a.targets.length===2 && a.targets.every(t=>verbs.includes(t)))) c.adaptation=null;
  const targets = c.adaptation?.targets || ['sings','sings'];
  targets.forEach((v,i)=>field('target'+i).value=v);
  const previous = c.adaptation?.prediction;
  field('track').value=verbs.includes(previous?.word)?previous.word:targets[0];
  field('fresh').value=freshPrompts.includes(previous?.prompt)?previous.prompt:freshPrompts[0];
  field('prompt').value=field('fresh').value;
  field('prediction').value='';
  baseline();
  predictionFeedback(c.adaptation);
  field('comparisonLab').hidden=field('inferenceLab').hidden=!c.adaptation;
  field('adaptStatus').textContent = c.adaptation ? 'Adapted copy ready. Desired words: '+targets.join(', ')+'.' : '';
  if (c.adaptation) compare();
  clearSample();
}
function inferenceModel() {
  return field('source').value==='base' ? checkpoint.base : checkpoint.adaptation.model;
}
field('adaptForm').onsubmit = event => {
  event.preventDefault();
  const targets = [field('target0').value,field('target1').value];
  const prediction={word:field('track').value,prompt:field('fresh').value,direction:field('prediction').value};
  if (!Object.hasOwn(predictionDescriptions,prediction.direction)) return;
  const pairs = targets.map((v,i)=>[examples[i].split(' '),checkpoint.base.vocab.indexOf(v)-1]);
  let model = checkpoint.base;
  for (let step=1;step<=16;step++) model=trainCourseEpoch(model,pairs,.06,checkpoint.seed,step);
  checkpoint.adaptation={targets,model,prediction};
  const saved = saveKeptCheckpoint(checkpoint);
  display(checkpoint);
  if (!saved) field('adaptStatus').textContent+=' Browser storage is unavailable. This copy lasts for this visit.';
};
for (const id of ['target0','target1']) field(id).onchange = () => {
  field('adaptStatus').textContent=checkpoint.adaptation ?
    'The displayed copy used '+checkpoint.adaptation.targets.join(', ')+'. Train again to apply your choices.' :
    'Ready to train with your chosen endings.';
};
field('track').onchange=field('fresh').onchange=()=>{
  field('prediction').value='';
  baseline();
  field('prompt').value=field('fresh').value;
  if (checkpoint.adaptation) compare();
  clearSample();
};
field('source').onchange=field('prompt').onchange=clearSample;
field('generate').onclick=()=>{
  const model=inferenceModel(), prefix=field('prompt').value.split(' ');
  const token=model.vocab.indexOf(field('track').value)-1;
  const before=model.readout[0][token], body=field('steps');
  const random=randomStream(crypto.getRandomValues(new Uint32Array(1))[0]);
  body.replaceChildren();
  const words=[];
  for (let i=0;i<8;i++) {
    const probabilities=courseForecast(model,prefix);
    let draw=random();
    let index=probabilities.findIndex(p=>(draw-=p)<=0);
    if(index<0) index=probabilities.length-1;
    const word=model.vocab[index+1];
    prefix.push(word); words.push(word);
    addRow(body,[i+1,word,percent(probabilities[index])]);
    if(word==='.') break;
  }
  field('tracePanel').hidden=false;
  field('sampleResult').textContent=prefix.join(' ').replaceAll(' .','.')+
    (words.at(-1)==='.'?' (end token)':' (8-token limit)');
  field('weightResult').textContent='Output weight (feature 1 → '+field('track').value+'): before '+before.toFixed(8)+
    ' · after '+model.readout[0][token].toFixed(8)+'.';
};
field('importRun').onchange=async event=>{
  const file=event.target.files[0]; if(!file) return;
  try {
    if(file.size>2e6) throw Error();
    const c=checkpointFromReport(JSON.parse(await file.text()));
    if(!validCheckpoint(c)) throw Error();
    display(c);
    field('importStatus').textContent=saveKeptCheckpoint(c)?'Opened and saved the selected checkpoint.':'Opened for this visit. Browser storage is unavailable.';
  } catch {field('importStatus').textContent='Choose a run JSON downloaded from the capstone.';}
  event.target.value='';
};
for(const id of ['target0','target1','track']) options(id,verbs);
options('fresh',freshPrompts);
options('prompt',[...examples,...freshPrompts]);
field('prompt').value=freshPrompts[0];
display(loadKeptCheckpoint());
