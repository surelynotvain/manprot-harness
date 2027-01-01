/* The message box: mode, options, model, commands, sending and stopping. */
import { answering, chatLocked, deviceLocked, fire, modelLocked, nice, on, store } from './store.js';
import { $, button, gigabytes, icon, make, megabytes, rate, toast } from './dom.js';
import { get, modelAction, post, quiet, setting } from './api.js';
import { closeMenu, installMenu, redrawMenu } from './menu.js';
import { scrollDown } from './transcript.js';
import { addFile, pickFile } from './files.js';
import { isStory, sendMove } from './story.js';

const input = $('input');
const box = $('message');

const MODES = {
  chat: { title: 'What are we working on?', box: 'Send a message', hint: 'Ask questions and get help with your files' },
  agent: { title: 'What should I take care of?', box: 'Describe the task and what to check',
    hint: 'Uses its tools to finish a task, then checks the result' },
  dungeon: { title: 'Where does your adventure begin?', box: '', hint: 'Write how it starts, and the story goes on from there' },
};
const EFFORT = [['off', 'Off'], ['low', 'Low'], ['medium', 'Medium']];
const MEMORY = [['off', 'This message only'], ['1', 'The last exchange'], ['all', 'The whole chat']];
const shortGpu = (name) => name.replace(/^(AMD|NVIDIA|Intel\(R\))\s+/i, '');

/* ---- text, send and stop ---- */
function fit() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, window.innerHeight * 0.38) + 'px';
}
export function write(text) {
  input.value = text;
  fit();
  sync();
  drawCommands();
}
export function sync() {          // which of send and stop are offered
  const state = store.state;
  const running = !!state && (answering() || state.queued.length > 0);
  const blank = !input.value.trim();
  $('stop').hidden = !running;
  $('stop').disabled = !!state?.canceling && !state.queued.length;
  $('stop').title = $('stop').disabled ? 'Stopping…' : 'Stop (Esc)';
  $('send').hidden = running && blank;
  $('send').disabled = blank || !store.online;
  const key = state?.prefs.send === 'ctrl' ? 'Ctrl + Enter' : 'Enter';
  $('send').title = (running ? 'Send after this reply (' : 'Send (') + key + ')';
  box.classList.toggle('running', running);
}
function send() {
  const text = input.value.trim();
  if (!text || !store.online) return;
  write('');
  scrollDown(true);
  (isStory() ? sendMove(text) : post('/api/send', { text })).catch(() => { if (!input.value) write(text); });
}
export function stop() {
  if ($('stop').disabled) return;
  post('/api/stop').then((data) => unsent(data.queued)).catch(quiet);
}
function unsent(texts) {          // messages that were still waiting come back into the box
  if (texts?.length) write([...texts, input.value].filter(Boolean).join('\n'));
}
on('unsent', unsent);
on('write', write);
$('send').addEventListener('click', send);
$('stop').addEventListener('click', stop);
input.addEventListener('input', () => { fit(); sync(); drawCommands(); });
input.addEventListener('keydown', (event) => {
  if (commandKey(event)) return;
  if (event.key !== 'Enter' || event.isComposing) return;
  const ctrl = event.ctrlKey || event.metaKey;
  if (ctrl || (store.state?.prefs.send !== 'ctrl' && !event.shiftKey)) {
    event.preventDefault();
    send();
  }
});
// A dropped file is added to the chat's folder instead of being opened by the browser.
document.addEventListener('dragover', (event) => { if (event.dataTransfer?.types.includes('Files')) event.preventDefault(); });
document.addEventListener('drop', (event) => {
  const files = [...(event.dataTransfer?.files || [])];
  if (!files.length) return;
  event.preventDefault();
  if (isStory()) return;
  for (const file of files.slice(0, 10)) addFile(file);
});

/* ---- commands, listed while the message is a lone "/word" ---- */
let commands = [];
let shown = [];
let chosen = 0;
get('/api/commands').then((data) => { commands = data.commands; }).catch(quiet);
function drawCommands() {
  const word = !isStory() && input.value.match(/^\/[\w-]*$/)?.[0];
  shown = word ? commands.filter((command) => command.name.startsWith(word)) : [];
  if (chosen >= shown.length) chosen = 0;
  $('slash-menu').hidden = !shown.length;
  $('slash-menu').replaceChildren(...shown.map((command, i) => {
    const node = button('', null, () => pickCommand(command));
    node.setAttribute('role', 'option');
    node.setAttribute('aria-selected', String(i === chosen));
    node.tabIndex = -1;
    const text = make('span', 'menu-text', command.name);
    if (command.args) text.append(make('span', 'command-args', command.args));
    text.append(make('small', '', command.text));
    node.append(text);
    return node;
  }));
}
function pickCommand(command) {
  input.focus();
  write(command.name + (command.args ? ' ' : ''));
  if (!command.args) send();
}
function commandKey(event) {
  if (!shown.length || event.isComposing) return false;
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    chosen = (chosen + (event.key === 'ArrowDown' ? 1 : -1) + shown.length) % shown.length;
    drawCommands();
    $('slash-menu').children[chosen].scrollIntoView({ block: 'nearest' });
  } else if (event.key === 'Tab' || (event.key === 'Enter' && !event.shiftKey)) {
    pickCommand(shown[chosen]);
  } else if (event.key === 'Escape') {
    shown = [];
    $('slash-menu').hidden = true;
    event.stopPropagation();
  } else return false;
  event.preventDefault();
  return true;
}

/* ---- mode ---- */
const modes = [...$('modes').children];
const change = (body) => setting(body).catch(() => fire('state'));
for (const node of modes) node.addEventListener('click', () => {
  if (store.state && store.state.settings.mode !== node.dataset.mode) change({ mode: node.dataset.mode });
  input.focus();
});
$('modes').addEventListener('keydown', (event) => {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
  if (!step) return;
  event.preventDefault();
  const next = modes[(modes.indexOf(document.activeElement) + step + modes.length) % modes.length];
  next.focus();
  change({ mode: next.dataset.mode });
});

/* ---- the + menu, web search and thinking ---- */
const choice = (key, [value, label]) => ({ label, checked: store.state.settings[key] === value, run: () => change({ [key]: value }) });
const efforts = () => [{ heading: 'Thinking before it answers' }, ...EFFORT.map((entry) => choice('effort', entry))];
installMenu('options', () => {
  const { model, dev } = store.state;
  const items = [{ label: 'Add a text file…', icon: 'file', run: pickFile }, { line: true }];
  items.push({ heading: 'What the model remembers' }, ...MEMORY.map((entry) => choice('memory', entry)));
  // A model that was not trained to think is not offered it. The chip turns it off when a saved chat has it on.
  if (dev && model.thinking !== false) items.push({ line: true }, ...efforts());
  return items;
});
$('web-button').addEventListener('click', () => change({ web: !store.state.settings.web }));
$('effort-button').addEventListener('click', (event) => {
  if (store.state.model.thinking !== false) return;
  event.stopImmediatePropagation();       // before the menu's own listener, so no choices open
  change({ effort: 'off' });
});
installMenu('effort', efforts);

/* ---- the model menu ---- */
installMenu('model', () => {
  const { models, model, device } = store.state;
  const busy = modelLocked();
  const here = models.filter((entry) => entry.runs && entry.installed);
  const items = here.map((entry) => ({
    label: entry.label, detail: entry.latest ? 'Latest' : entry.detail || '', disabled: busy,
    checked: model.provider === 'local' && entry.path === model.path,
    run: () => { if (model.provider !== 'local' || entry.path !== model.path || !model.ready) modelAction('use', { name: entry.name }); },
  }));
  if (items.length) items.unshift({ heading: 'Model' });
  if (model.ready && model.provider === 'local') items.push({ label: 'Unload', icon: 'stop', disabled: deviceLocked(), run: () => modelAction('unload') });
  if (model.ready && model.gpu_name) {
    items.push({ line: true }, { heading: 'Runs on' }, ...[['benchmark', 'The fastest'], ['gpu', shortGpu(model.gpu_name)], ['cpu', 'Processor']]
      .map(([value, label]) => ({ label, disabled: deviceLocked(), checked: device === value,
        detail: value === 'benchmark' || !model.measured?.[value] ? '' : rate(model.measured[value]),
        run: () => { if (device !== value) modelAction('device', { device: value }); } })));
  }
  if (items.length) items.push({ line: true });
  items.push({ label: 'Get more models…', icon: 'compass', run: () => fire('settings', 'discover') });
  return items;
});
$('model-cancel').addEventListener('click', () => modelAction('unload'));
function showModel() {            // its name, and where it runs or what it is waiting for
  const state = store.state;
  if (!state) return;
  const model = state.model;
  const local = model.provider === 'local';
  const task = state.busy && !answering() ? state.busy.split(/[\s:]/)[0].toLowerCase() : '';
  $('model-name').textContent = model.label;
  $('model-sub').textContent = !store.online ? 'offline' : state.canceling ? 'Stopping…'
    : model.canceling ? 'canceling' : !local ? 'via ' + model.provider : !model.installed ? 'not downloaded'
      : task || (!model.ready ? (answering() ? 'loading' : 'not loaded') : model.gpu ? 'GPU' : 'CPU');
  $('model-cancel').hidden = model.activity !== 'Loading' || model.canceling || !store.online;
  const speed = model.measured?.[model.gpu ? 'gpu' : 'cpu'];
  $('model-button').title = !store.online ? 'The harness is not running. This page reconnects when it starts again.'
    : model.activity ? nice(state.busy || model.activity)
      : 'Model and device' + (local && model.ready ? ' · ' + (model.gpu ? shortGpu(model.device) : 'CPU') + (speed ? ' · ' + rate(speed) : '') : '');
}
on('online', () => { showModel(); sync(); });

/* ---- the offer to download a missing model ---- */
function showDownload() {
  const { model, models, download } = store.state;
  const missing = model.provider === 'local' && !model.installed;
  $('get-model').hidden = !missing;
  if (!missing) return;
  const entry = models.find((item) => item.name === model.name);
  const mine = download?.name === model.name ? download : null;
  const going = mine?.state === 'running';
  $('get-model-text').textContent = model.label + ' is not on this computer yet. It is a ' +
    (entry ? gigabytes(entry.bytes) : 'large') + ' download from Hugging Face.';
  $('get-model-button').hidden = going;
  $('get-model-button').disabled = !entry;
  const bar = $('get-model').querySelector('.progress');
  bar.hidden = !going;
  if (going) bar.firstElementChild.style.width = (100 * mine.done / mine.total).toFixed(1) + '%';
  $('get-model-status').textContent = !entry ? 'This model has no download here. Start the harness with --release.'
    : going ? megabytes(mine.done) + ' of ' + megabytes(mine.total) + ' · ' + megabytes(mine.speed) + '/s'
      : mine?.state === 'failed' ? 'The download failed: ' + mine.error
        : mine?.state === 'canceled' ? 'Download canceled. It continues where it stopped.' : '';
}
$('get-model-button').addEventListener('click', () => modelAction('download', { name: store.state.model.name }));

/* ---- state ---- */
on('state', () => {
  const state = store.state;
  const { settings, model, dev } = state;
  const locked = chatLocked();
  if (locked && !chatLocked(store.before)) closeMenu();
  else redrawMenu();
  const mode = MODES[settings.mode] || MODES.chat;
  $('modes').hidden = !dev || settings.mode === 'dungeon';
  $('options-button').title = 'Add a file, or change memory' + (dev ? ' and thinking' : '');
  for (const node of modes) {
    const on = node.dataset.mode === settings.mode;
    node.setAttribute('aria-checked', String(on));
    node.tabIndex = on ? 0 : -1;
    node.title = MODES[node.dataset.mode].hint;
    node.disabled = locked;
  }
  const story = isStory();
  if (!story) input.placeholder = mode.box;
  $('options-button').parentElement.hidden = story;
  $('welcome').querySelector('h1').textContent = mode.title;
  $('welcome-text').textContent = settings.mode !== 'chat' ? mode.hint + '.'
    : model.provider === 'local' ? model.label + ' runs on this computer. Your chats stay here.' : model.label;
  $('options-button').disabled = locked;
  $('web-button').hidden = story;
  $('web-button').disabled = locked;
  $('web-button').setAttribute('aria-pressed', String(!!settings.web));
  $('web-button').title = settings.web ? 'Web search is on: the model can search the web and read pages'
    : 'Web search is off: the model answers from what it knows';
  const thinking = settings.effort !== 'off';
  $('effort-button').parentElement.hidden = !dev || story || (!thinking && model.thinking !== true);
  $('effort-button').disabled = locked;
  $('effort-button').classList.toggle('on', thinking);
  $('effort-button').title = model.thinking === false ? 'Thinking is on. Press to turn it off.' : 'Thinking before it answers';
  $('effort-level').textContent = EFFORT.find(([value]) => value === settings.effort)[1];
  const note = story ? '' : nice((state.thinking_note || '').replace(/\s*Use \/think off[^.]*\.\s*$/, ''));
  $('note').textContent = note;
  $('note').hidden = !note;
  $('queued').replaceChildren(...state.queued.slice(0, 5)
    .map((text) => make('div', '', text ? 'Queued: ' + text.replace(/\s+/g, ' ') : 'The story goes on when the model is ready.')));
  showModel();
  showDownload();
  sync();
});
window.addEventListener('resize', fit);
export function startComposer() {
  fit();
  sync();
  input.focus();
}
