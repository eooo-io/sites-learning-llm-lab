const keptCheckpointKey = 'llm-lab-kept-checkpoint-v1';
function checkpointFromReport(report) {
  const {arm,epoch} = report.decision;
  return {version:1, arm, epoch, seed:report.config.seed, corpus:report.config.corpus,
    base:report.selected, adaptation:null};
}
function saveKeptCheckpoint(checkpoint) {
  try {
    localStorage.setItem(keptCheckpointKey, JSON.stringify(checkpoint));
    return true;
  } catch { return false; }
}
function loadKeptCheckpoint() {
  try { return JSON.parse(localStorage.getItem(keptCheckpointKey)); }
  catch { return null; }
}
