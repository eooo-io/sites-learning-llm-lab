// The presentation switch belongs to the viewer. Changing views never runs a model.
let presenting = false;
try { presenting = sessionStorage.getItem('lab-presentation') === 'on'; } catch {}
let visibleResult = false;
let classroomPath = '';
function paintClassroom() {
  const active = presenting && !!classroomPath;
  document.documentElement.classList.toggle('presenting', active);
  document.documentElement.classList.toggle('coverResults', active && !visibleResult);
  const reveal = document.getElementById('classReveal');
  reveal.hidden = !active;
  reveal.textContent = visibleResult ? 'Cover result' : 'Reveal result';
  reveal.setAttribute('aria-expanded', String(visibleResult));
  document.getElementById('classMode').setAttribute('aria-pressed', String(active));
}
function setClassroomRoute(route) {
  const id = route?.task[0] || '';
  if (id !== classroomPath) visibleResult = false;
  classroomPath = id;
  document.getElementById('classTools').hidden = !route;
  paintClassroom();
}
document.getElementById('classMode').addEventListener('click', () => {
  presenting = !presenting;
  visibleResult = false;
  try { sessionStorage.setItem('lab-presentation', presenting ? 'on' : 'off'); } catch {}
  paintClassroom();
});
document.getElementById('classReveal').addEventListener('click', () => {
  visibleResult = !visibleResult;
  paintClassroom();
});

// Keep the experiment's primary reading near its controls on narrow screens.
const resultPanel = document.getElementById('result');
if (resultPanel) {
  const reading = document.createElement('p');
  reading.className = 'phoneReading';
  reading.setAttribute('data-presentation-result', '');
  document.getElementById('controls').after(reading);
  const from = selector => resultPanel.querySelector(selector)?.textContent.trim() || '';
  function rowFor(word) {
    const row = [...resultPanel.querySelectorAll('tbody tr')].find(row => row.firstElementChild?.textContent === word);
    return row?.cells.length >= 3 ? word + ' · ' + row.cells[1].textContent + ' → ' + row.cells[2].textContent : '';
  }
  function updateReading() {
    const pair = classroomPath === 'pairs' ? [...resultPanel.querySelectorAll('.chip')].map(e=>e.firstChild.textContent).join(' → ') : '';
    const getReading = {
      tokenize: () => from('.meta'), pairs: () => pair,
      'training-step': () => from('.note'), train: () => from('.curvekey'),
      generate: () => from('[data-mobile-reading]'), checkpoints: () => from('.generated'),
      attention: () => rowFor('barks'), 'training-data': () => rowFor('glows')
    };
    reading.textContent = getReading[classroomPath]?.() || '';
    reading.hidden = !reading.textContent;
  }
  new MutationObserver(updateReading).observe(resultPanel, {childList:true, subtree:true, characterData:true});
}
if(document.body.dataset.classroomPage) setClassroomRoute({task:[document.body.dataset.classroomPage]});
