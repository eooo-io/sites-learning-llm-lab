/* Shared by the training lab and the standalone 3D assembly. */
const contextRoute = (() => {
  const tokens = animal => ['the', animal, 'near', 'the', 'gate'];
  const stages = ['Input embedding', 'Block 1 attention', 'Block 1 feed-forward', 'Block 2 attention', 'Block 2 feed-forward', 'Vocabulary readout'];
  const chips = ['HBM', 'On-chip storage', 'Matrix units', 'Arithmetic units'];
  const components = [1, 5, 8, 12, 15, 17];
  const componentStage = component => components.findIndex(end => component <= end);
  function integer(value, max, fallback) {
    return value !== null && /^\d+$/.test(value) && Number(value) <= max ? Number(value) : fallback;
  }
  function read(url = new URL(location.href)) {
    const p = url.searchParams, pos = integer(p.get('pos'), 4, 4), stage = integer(p.get('stage'), 5, 0);
    const component = integer(p.get('component'), 17, components[stage]);
    return {pos, stage, component:componentStage(component) === stage ? component : components[stage],
      view:['assembly','gpu'].includes(p.get('view')) ? p.get('view') : 'lab',
      guess:integer(p.get('guess'), 6, null), chip:integer(p.get('chip'), 3, 0),
      animal:p.get('animal') === 'cat' ? 'cat' : 'dog'};
  }
  function url(state, destination, base = location.href) {
    const u = new URL(base);
    for(const key of ['pos','stage','component','animal','chip','guess']) {
      if(state[key] == null) u.searchParams.delete(key);
      else u.searchParams.set(key, String(state[key]));
    }
    u.searchParams.set('view', destination);
    u.hash = destination === 'observatory' ? '3d-assembly' : 'learn/attention/layers';
    return u.href;
  }
  return {tokens, stages, chips, components, componentStage, read, url};
})();
