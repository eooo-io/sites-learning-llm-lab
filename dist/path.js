const pathStorageKey = 'llm-lab-eight-module-path-v1';
let pathNotebook = {};
try { pathNotebook = JSON.parse(localStorage.getItem(pathStorageKey)) || {}; } catch {}
const pathGet = id => document.getElementById(id);
const pathHref = (slug, lab = slug) => '#learn/' + slug + (lab === slug ? '' : '/' + lab);
const moduleLabel = i => 'Module ' + (i + 1);
function savePath() {
  try { localStorage.setItem(pathStorageKey, JSON.stringify(pathNotebook)); } catch {}
}
function courseRoute(hash) {
  const match = /^#learn\/([a-z-]+)(?:\/([a-z-]+))?$/.exec(hash);
  if (!match) return null;
  const index = coursePath.findIndex(module => module.slug === match[1]);
  if (index === -1) return null;
  const module = coursePath[index];
  const task = module.tasks.find(item => item[0] === match[2]) || module.tasks[0];
  return { index, module, task };
}
function renderOutline() {
  pathGet('courseOutline').innerHTML = coursePath.map(({ slug, title, summary }) =>
    '<li><a href="' + pathHref(slug) + '">' + title + '</a>' +
    (pathNotebook[slug]?.done ? ' <span class="pathDone">Completed</span>' : '') + '<p>' + summary + '</p></li>'
  ).join('');
  const done = coursePath.filter(module => pathNotebook[module.slug]?.done).length;
  const resume = coursePath.findIndex(module => module.slug === pathNotebook.last);
  const el = pathGet('resumePath');
  el.hidden = resume < 0;
  if (resume >= 0) {
    const next = coursePath.findIndex(module => !pathNotebook[module.slug]?.done);
    const target = pathNotebook[coursePath[resume].slug]?.done && next >= 0 ? next : resume;
    el.innerHTML = done === coursePath.length
      ? '8 of 8 modules completed · <a href="capstone.html">Go to the capstone</a>'
      : done + ' of 8 modules completed · <a href="' + pathHref(coursePath[target].slug, pathNotebook[coursePath[target].slug]?.lab) + '">Resume ' + moduleLabel(target) + '</a>';
  }
}
function renderModule(route, focusTarget) {
  const { index, module, task } = route;
  const { slug, title, explanation, tasks, reflect, answer, bridge, checks, extraReflection, concept, coreTasks = tasks.length } = module;
  const sub = tasks.indexOf(task), [lab, actionTitle, action] = task;
  const entry = pathNotebook[slug] ??= {};
  pathNotebook.last = slug;
  entry.lab = lab;
  savePath();

  pathGet('moduleLesson').innerHTML =
    '<div class="pathTopline"><span class="eyebrow">' + moduleLabel(index) + ' of ' + coursePath.length + '</span><a href="./#course">Course outline</a></div>' +
    '<progress aria-label="Position in the course" max="' + coursePath.length + '" value="' + (index + 1) + '"></progress>' +
    '<h1 id="moduleTitle" tabindex="-1">' + title + '</h1><p class="moduleExplanation">' + explanation + '</p>' +
    (tasks.length > 1 ? '<details class="pathSubsteps"><summary>Optional decoder deep dives</summary><p>After the two guided experiments, follow the error backward and see how training examples combine.</p><ol>' + tasks.slice(coreTasks).map(([id, label]) =>
      '<li><a href="' + pathHref(slug, id) + '"' + (lab === id ? ' aria-current="step"' : '') + '>' + label + '</a></li>').join('') + '</ol></details>' : '');

  const instruction = pathGet('guidedTask');
  instruction.hidden = false;
  instruction.innerHTML = '<div class="eyebrow">' + (sub >= coreTasks ? 'OPTIONAL DEEP DIVE' : coreTasks > 1 ? 'EXPERIMENT ' + (sub + 1) + ' OF ' + coreTasks : 'TRY IT') + '</div>' +
    '<h2>' + actionTitle + '</h2>' + (module.taskNotes?.[lab] ? '<p>' + module.taskNotes[lab] + '</p>' : '') + '<p>' + action + '</p>';

  const nextSub = sub + 1 === coreTasks ? null : tasks[sub + 1], previousSub = tasks[sub - 1];
  const previous = coursePath[index - 1], next = coursePath[index + 1];
  const footer = pathGet('moduleFinish');
  footer.innerHTML = (concept ? '<section class="pathConcept"><h2>What just happened?</h2><p>' + (lab === 'decoder-step' ? 'Read the target probability and cross-entropy loss before and after the optimizer step. Calculating gradients alone leaves both numbers unchanged.' : lab === 'mini-batch' ? 'A mini-batch evaluates several examples at the same weights and averages their gradients before one update.' : lab === 'training-order' ? 'Separate updates evaluate the second example at weights already changed by the first. Reversing the order can therefore change the final forecast.' : concept) + '</p></section>' : '') + '<div class="pathReflection"><h2>Check your understanding</h2><label for="moduleNote">' + reflect + '</label>' +
    '<textarea id="moduleNote" rows="2" placeholder="Your observation, saved in this browser"></textarea>' +
    '<details><summary>Compare your reasoning</summary><p>' + answer + '</p>' +
    (extraReflection && sub >= coreTasks ? '<p><strong>' + extraReflection[0] + '</strong> ' + extraReflection[1] + '</p>' : '') + '</details></div>' +
    (checks && !nextSub ? '<details class="pathChecks"><summary>Optional knowledge checks</summary><ul>' + checks.map(([id, label]) =>
      '<li><a href="checks.html#' + id + '">' + label + '</a></li>').join('') + '</ul></details>' : '') +
    '<p class="lessonTransition">' + (nextSub ? (sub >= coreTasks ? 'Continue the optional deep dive, or go straight to the capstone.' : 'Now find where the earlier word first changes the decoder’s prediction.') : bridge) + '</p>' +
    '<div class="pathActions">' +
      (nextSub ? '<a class="lessonStart" href="' + pathHref(slug, nextSub[0]) + '">Next experiment · ' + nextSub[1] + '</a>'
        : '<a class="lessonStart" id="completeModule" href="' + (next ? pathHref(next.slug) : 'capstone.html') + '">' +
          (next ? 'Continue to ' + moduleLabel(index + 1) + ' · ' + next.title : 'Finish Module 8 and start the capstone') + '</a>') +
    (sub >= coreTasks && nextSub ? '<a href="capstone.html">Go to the capstone</a>' : '') + (previousSub ? '<a href="' + pathHref(slug, previousSub[0]) + '">Previous experiment</a>'
      : previous ? '<a href="' + pathHref(previous.slug) + '">Back to ' + moduleLabel(index - 1) + '</a>'
      : '<a href="./#course">Back to the course outline</a>') + '</div>';

  if (slug === 'training-step') addBiasExperiment(footer);
  if (slug === 'train') pathGet('completeModule').textContent = 'Module 5 · Generate with your model';
  if (slug === 'training-step' || slug === 'train') attachFundamentals(footer, slug);
  attachJourneyExperiments(footer, slug, lab);
  const note = pathGet('moduleNote');
  note.value = entry.note || '';
  note.oninput = () => { entry.note = note.value; savePath(); };
  pathGet('completeModule')?.addEventListener('click', () => { entry.done = true; savePath(); });
  if (focusTarget === 'task') {
    instruction.focus({ preventScroll: true });
    instruction.scrollIntoView({ behavior: 'instant' });
  } else if (focusTarget === 'module') {
    pathGet('moduleTitle').focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: 'instant' });
  }
}

function addBiasExperiment(footer) {
  const box = document.createElement('details');
  box.innerHTML = '<summary>Optional · Try a weight and a bias</summary><p>In this separate one-input model, predict which slider can change the score when the input is zero. Move the weight, then the bias. Switch the input to one and try again.</p>';
  for (const [name, min, max, initial] of [['Input',0,1,0],['Weight',-3,3,1],['Bias',-3,3,0]]) {
    box.insertAdjacentHTML('beforeend','<label>'+name+' <input type="range" min="'+min+'" max="'+max+'" value="'+initial+'"></label>');
  }
  box.insertAdjacentHTML('beforeend','<p><output></output></p><p>The weight scales the input. The <strong>bias</strong> is an adjustable offset added to the score, even when the input is zero.</p>');
  function updateScore() {
    const [input, weight, bias] = [...box.querySelectorAll('input')].map(control => Number(control.value));
    box.querySelector('output').textContent = 'Score = weight × input + bias = '+weight+' × '+input+' + ('+bias+') = '+(weight*input+bias);
  }
  box.oninput = updateScore;
  updateScore();
  footer.querySelector('.pathConcept').after(box);
}
