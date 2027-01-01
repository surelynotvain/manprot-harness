/* Dungeon: the start of an adventure, the moves under it, its text, and the panel with its notes and world. */
import { answering, canChange, chatLocked, fire, on, store } from './store.js';
import { $, button, icon, make } from './dom.js';
import { post, quiet } from './api.js';
import { blocks, scrollDown } from './transcript.js';

const KINDS = {
  do: { label: 'Do', box: 'What do you do?', hint: 'Something you do. “open the door” becomes “You open the door.”' },
  say: { label: 'Say', box: 'What do you say?', hint: 'Something you say out loud' },
  story: { label: 'Story', box: 'What happens?', hint: 'Text that goes into the story as you write it' },
  guide: { label: 'Guide', box: 'What should the next part be about?', hint: 'A wish for the next part. It does not become part of the story' },
};
const input = $('input');
let kind = 'do';
let turn = false;                 // the box for a move is open

export const isStory = (state = store.state) => state?.settings.mode === 'dungeon';
const request = (action, fields) => post('/api/story', { action, session: store.state.session.id, ...fields });
const move = (name, text = '') => request('move', { kind: name, text });
const parts = () => [...blocks.values()].filter((block) => block.kind === 'part');

/* ---- taking a turn ---- */
function choose(name) {
  kind = name;
  for (const node of $('kinds').querySelectorAll('[data-kind]')) node.setAttribute('aria-checked', String(node.dataset.kind === name));
  input.placeholder = KINDS[name].box;
}
$('kinds').prepend(...Object.entries(KINDS).map(([name, { label, hint }]) => {
  const node = button('', label, () => { choose(name); input.focus(); });
  node.dataset.kind = name;
  node.setAttribute('role', 'radio');
  node.title = hint;
  return node;
}));
$('kinds').addEventListener('keydown', (event) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  if (!step || !event.target.dataset.kind) return;
  event.preventDefault();
  const names = Object.keys(KINDS);
  choose(names[(names.indexOf(kind) + step + names.length) % names.length]);
  $('kinds').querySelector('[data-kind="' + kind + '"]').focus();
});
export function openTurn(text) {
  turn = true;
  choose(kind);
  drawStory();
  input.focus();
  if (text) fire('write', text);
}
function closeTurn() {
  turn = false;
  drawStory();
}
export function escapeTurn() {    // Esc in the box
  if (!isStory() || !turn || !store.state.story?.parts) return false;
  closeTurn();
  $('turn').focus();
  return true;
}
$('kinds-close').addEventListener('click', escapeTurn);
// The message box hands its text over here while an adventure is open.
export function sendMove(text) {
  const begun = !!store.state.story?.parts;
  if (begun) turn = false;
  return begun ? move(kind, text) : request('begin', { text });
}
on('unsent', (texts, name) => {   // a move that was stopped comes back into the box
  if (!texts?.some(Boolean) || !isStory()) return;
  if (KINDS[name]) kind = name;
  openTurn();
});

$('turn').addEventListener('click', () => openTurn());
const act = (run) => () => { scrollDown(true); run().catch(quiet); };
$('continue').addEventListener('click', act(() => move('continue')));
$('retry').addEventListener('click', act(() => move('retry')));
$('erase').addEventListener('click', act(() => request('erase')));
$('edit').addEventListener('click', () => { const last = parts().at(-1); if (last) editPart(last); });
export const storyAction = (name) => $(name).click();

/* ---- editing a part in its place ---- */
export function editPart(block) {
  if (!canChange() || block.node.classList.contains('editing')) return;
  const area = make('textarea');
  area.value = block.text;
  area.setAttribute('aria-label', 'Edit this part');
  const size = () => { area.style.height = 'auto'; area.style.height = area.scrollHeight + 'px'; };
  const done = () => { block.node.classList.remove('editing'); drawPart(block); };
  const save = () => {
    const text = area.value.trim();
    if (!text || text === block.text) { done(); return; }
    request('edit', { index: block.index, text }).then(() => { block.text = text; done(); }).catch(quiet);
  };
  const actions = make('div', 'actions');
  actions.append(button('button text', 'Cancel', done), button('button primary', 'Save', save));
  area.addEventListener('input', size);
  area.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') { event.stopPropagation(); done(); }
    else if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); save(); }
  });
  block.node.classList.add('editing');
  block.node.replaceChildren(area, actions);
  size();
  area.focus();
  block.node.scrollIntoView({ block: 'nearest' });
}
export function drawPart(block) {
  if (block.node.classList.contains('editing')) return;
  block.node.className = 'block part' + (block.player ? ' player' : '') + (block.move === 'guide' ? ' guide' : '') + (block.live ? ' live' : '');
  const lines = block.text.split(/\n\s*\n/).filter((line) => line.trim());
  block.node.replaceChildren(...(lines.length ? lines : ['']).map((line) => make('p', '', line.trim())));
}
on('part', drawPart);
$('blocks').addEventListener('dblclick', (event) => {
  const block = blocks.get(Number(event.target.closest('.part')?.dataset.blockId));
  if (block && !block.live && !event.target.closest('textarea, button')) { getSelection().removeAllRanges(); editPart(block); }
});

/* ---- notes and world ---- */
let drawnAs = '';
let notesFor = '';
function toggleWorld(show) {
  $('world').hidden = !show;
  $('world-button').setAttribute('aria-pressed', String(show));
  drawnAs = '';
  if (show) { fire('files', false); drawWorld(); }
  fire('frame');
}
$('world-button').addEventListener('click', () => toggleWorld($('world').hidden));
$('world-close').addEventListener('click', () => toggleWorld(false));
on('files-open', () => { if (!$('world').hidden) toggleWorld(false); });
$('world-notes').addEventListener('change', (event) => request('notes', { text: event.target.value }).catch(quiet));

const world = () => structuredClone(store.state.story.world);
const change = (run) => {
  const next = world();
  run(next);
  delete next.condition;
  request('world', { world: next }).catch(() => { drawnAs = ''; drawWorld(); });
};
function field(value, label, save, placeholder = '') {
  const node = make('input');
  node.value = value;
  node.placeholder = placeholder;
  node.setAttribute('aria-label', label);
  node.disabled = !canChange();
  node.addEventListener('change', () => save(node.value.trim()));
  node.addEventListener('keydown', (event) => { if (event.key === 'Enter') node.blur(); });
  return node;
}
function remove(label, run) {
  const node = button('icon small', null, run);
  node.title = label;
  node.setAttribute('aria-label', label);
  node.disabled = !canChange();
  node.append(icon('close'));
  return node;
}
function list(title, key, placeholder) {    // entries that are one line of text
  const rows = store.state.story.world[key];
  const node = make('section');
  node.append(make('h3', '', title), ...rows.map((text, i) => {
    const row = make('div', 'entry');
    row.append(field(text, title, (value) => change((next) => { if (value) next[key][i] = value; else next[key].splice(i, 1); })),
      remove('Remove ' + text, () => change((next) => next[key].splice(i, 1))));
    return row;
  }), field('', 'Add to ' + title.toLowerCase(), (value) => { if (value) change((next) => next[key].push(value)); }, placeholder));
  return node;
}
function person(entry, i) {
  const node = make('div', 'person');
  const head = make('div', 'entry');
  head.append(field(entry.name, 'Name', (value) => change((next) => { if (value) next.people[i].name = value; else next.people.splice(i, 1); })),
    remove('Forget ' + entry.name, () => change((next) => next.people.splice(i, 1))));
  node.append(head, field(entry.goal, 'Goal', (value) => change((next) => { next.people[i].goal = value; }), 'What they want'),
    ...entry.memories.map((text, j) => {
      const row = make('div', 'entry memory');
      row.append(make('span', '', text), remove('Forget this', () => change((next) => next.people[i].memories.splice(j, 1))));
      return row;
    }));
  return node;
}
function drawWorld() {
  const story = store.state.story;
  if (!story || $('world').hidden) return;
  if (notesFor !== store.state.session.id || document.activeElement !== $('world-notes')) $('world-notes').value = story.notes;
  notesFor = store.state.session.id;
  const now = JSON.stringify([store.state.session.id, story.world, canChange()]);
  if (now === drawnAs || (drawnAs && $('world-facts').contains(document.activeElement) && document.activeElement.matches('input') && document.activeElement.value)) return;
  drawnAs = now;
  $('world-facts').hidden = !story.world;
  if (!story.world) return;
  const { health, condition, place, people } = story.world;
  const body = make('section');
  const meter = make('div', 'health');
  const level = make('input');
  level.type = 'range';
  level.min = 0;
  level.max = 100;
  level.value = health;
  level.disabled = !canChange();
  level.setAttribute('aria-label', 'Health');
  level.addEventListener('change', () => change((next) => { next.health = Number(level.value); }));
  meter.append(level, make('span', '', health + ' · ' + condition));
  body.append(make('h3', '', 'Health'), meter);
  const where = make('section');
  where.append(make('h3', '', 'Place'), field(place, 'Place', (value) => change((next) => { next.place = value; }), 'Where you are'));
  const met = make('section');
  met.append(make('h3', '', 'People'), ...people.map(person),
    field('', 'Add a person', (name) => { if (name) change((next) => next.people.push({ name, goal: '', memories: [] })); }, 'Add a person'));
  $('world-facts').replaceChildren(body, list('Items', 'items', 'Add an item'), list('Party', 'party', 'Add a companion'), where, met,
    list('Places you know', 'places', 'Add a place'), list('What you did', 'deeds', 'Add a deed'));
}

/* ---- the state of the page ---- */
function drawStory() {
  const state = store.state;
  if (!state) return;
  const story = isStory(state);
  const begun = story && !!state.story?.parts;
  const busy = chatLocked();
  $('app').classList.toggle('story', story);
  $('app').classList.toggle('begun', begun);
  $('app').classList.toggle('blur-names', !!state.prefs.blur);
  const model = $('model-cancel').parentElement;
  const bar = begun && !turn;
  $('moves').hidden = !bar;
  $('message').hidden = bar;
  if (bar !== (model.id === 'moves')) {       // the model and Stop are in whichever of the two bars is shown
    const target = bar ? $('moves') : $('box-bar');
    const last = bar ? null : $('send');
    for (const id of ['model-cancel', 'model-place', 'stop']) target.insertBefore($(id), last);
  }
  $('kinds').hidden = !begun;
  $('world-button').hidden = !begun;
  $('world-button').querySelector('.chip-label').textContent = state.story?.world ? 'World' : 'Notes';
  if (!begun && !$('world').hidden) toggleWorld(false);
  if (!story) { turn = false; return; }
  if (!begun) input.placeholder = '“You are …” Say who you are, where you are, and what has just happened.';
  else if (turn) choose(kind);
  const off = busy || !store.online;
  $('turn').disabled = off;
  $('continue').disabled = off;
  $('retry').disabled = off || !state.story.retry;
  $('edit').disabled = off;
  $('erase').disabled = off || !state.story.erase;
  drawWorld();
}
on('state', drawStory);
on('online', drawStory);
on('workspace', () => { turn = false; notesFor = ''; });

// Typing with nothing chosen starts a turn, like in a chat.
document.addEventListener('keydown', (event) => {
  if (!isStory() || !store.state.story?.parts || turn || chatLocked() || event.key.length !== 1 || event.key === ' ' || event.ctrlKey || event.metaKey
      || event.altKey || document.querySelector('dialog[open]') || event.target.closest?.('input, textarea, button, #context-menu')) return;
  openTurn();                     // the key itself lands in the box, which has the focus now
});
