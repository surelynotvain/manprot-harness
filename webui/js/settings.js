/* The settings window. Only the open tab is drawn. */
import { desktop, modelLocked, nice, on, store, chatLocked } from './store.js';
import { $, gigabytes, icon, make, megabytes, plural, rate, toast } from './dom.js';
import { modelAction, post, quiet, saveFile, setting } from './api.js';
import { closeMenu } from './menu.js';
import { closeSide } from './sidebar.js';

const FORMATS = { fp32: '32-bit numbers', bf16: '16-bit numbers (bf16)', fp16: '16-bit numbers (fp16)' };
const TABS = { models: drawModels, discover: drawDiscover, runtime: drawRuntime, sandbox: drawSandbox, data: () => {}, general: drawGeneral };
const settings = $('settings-dialog');
let tab = 'models';
let armed = '';                 // the model whose remove button waits for a second press
let armedTimer = 0;
let looked = false;             // the published list was asked for since the dialog opened
let drawnAs = '';               // what the open tab last showed, so an unchanged state is not drawn again

const inUse = (entry) => entry.installed && store.state.model.provider === 'local' && entry.path === store.state.model.path;
function day(text) {
  const date = new Date(text + 'T00:00:00');
  return isNaN(date) ? '' : date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
}
function ago(moment) {
  const seconds = Date.now() / 1000 - moment;
  if (seconds < 90) return 'just now';
  if (seconds < 5400) return Math.round(seconds / 60) + ' minutes ago';
  if (seconds < 36 * 3600) return Math.round(seconds / 3600) + ' hours ago';
  return Math.round(seconds / 86400) + ' days ago';
}
function action(label, run, disabled) {
  const button = make('button', 'button small', label);
  button.type = 'button';
  button.disabled = !!disabled;
  button.addEventListener('click', run);
  return button;
}
function describe(title, ...lines) {       // the left part of a row: a title and muted lines under it
  const about = make('div', 'about');
  about.append(make('strong', '', title), ...lines.filter(Boolean).map((line) => make('span', '', line)));
  return about;
}

function removeButton(entry) {
  const asking = armed === entry.name;
  const button = make('button', 'icon small' + (asking ? ' armed' : ''), asking ? 'Remove?' : null);
  button.type = 'button';
  button.title = 'Remove from this computer';
  if (!asking) button.append(icon('trash'));
  button.addEventListener('click', () => {
    clearTimeout(armedTimer);
    if (asking) {
      armed = '';
      modelAction('remove', { name: entry.name });
      return;
    }
    armed = entry.name;
    armedTimer = setTimeout(() => { armed = ''; drawSettings(); }, 3000);
    drawSettings();
  });
  return button;
}

function modelRow(entry, discover) {
  const download = store.state.download && store.state.download.name === entry.name ? store.state.download : null;
  const going = !!download && download.state === 'running';
  const busy = !!store.state.download && store.state.download.state === 'running' && !going;
  const row = make('div', 'row');
  row.dataset.modelName = entry.name;
  const about = describe(entry.label, facts(entry, discover), entry.note);
  if (entry.latest) about.firstElementChild.append(make('span', 'pill', 'Latest'));
  if (discover && entry.url) about.firstElementChild.append(pageLink(entry));
  about.title = [entry.name, entry.step ? 'Step ' + entry.step.toLocaleString('en-US') : '', entry.stage, entry.path]
    .filter(Boolean).join('\n');
  if (going) {
    const bar = make('div', 'progress');
    const fill = make('div');
    fill.style.width = (100 * download.done / download.total).toFixed(1) + '%';
    bar.append(fill);
    about.append(bar, make('span', '', megabytes(download.done) + ' of ' + megabytes(download.total) +
      ' · ' + megabytes(download.speed) + '/s'));
  } else if (download && download.state === 'failed') {
    about.append(make('span', 'bad', 'The download failed: ' + download.error));
  } else if (download && download.state === 'canceled' && !entry.installed) {
    about.append(make('span', '', 'Download stopped. It carries on from where it stopped.'));
  }
  row.append(about);
  if (going) {
    row.append(action('Cancel', () => modelAction('cancel')));
  } else if (!entry.installed) {
    row.append(action(download && download.state !== 'done' ? 'Continue' : 'Download',
      () => modelAction('download', { name: entry.name }), busy));
  } else if (inUse(entry)) {
    row.append(make('span', 'tag', 'In use'));
  } else {
    row.append(action('Use', () => modelAction('use', { name: entry.name }), modelLocked()));
    if (!discover && entry.removable) row.append(removeButton(entry));
  }
  return row;
}
function facts(entry, dated) {      // one line of facts; each fact stays whole when the line wraps
  return [entry.tokens ? 'Trained on ' + (entry.tokens / 1e9).toFixed(1) + 'B tokens' : '',
    entry.context ? Math.round(entry.context / 1024) + 'k context' : '',
    entry.bytes ? gigabytes(entry.bytes) : '', dated ? day(entry.created) : '']
    .filter(Boolean).map((fact) => fact.replace(/ /g, '\u00a0')).join(' · ');
}
function pageLink(entry) {
  const link = make('a', 'out');
  link.href = entry.url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  link.title = 'Open ' + entry.name + ' on Hugging Face';
  link.append(icon('out'));
  return link;
}

function drawModels() {
  const rows = store.state.models.filter((entry) => entry.runs && (entry.installed ||
    (store.state.download && store.state.download.name === entry.name && store.state.download.state !== 'done')));
  if (rows.length) {
    $('model-list').replaceChildren(...rows.map((entry) => modelRow(entry, false)));
  } else {
    const row = make('div', 'row');
    row.append(describe('No model on this computer yet', 'Pick one in Discover. A model is about a 1 GB download.'),
      action('Open Discover', () => showTab('discover')));
    $('model-list').replaceChildren(row);
  }
  $('models-home').textContent = 'Downloads are kept in ' + store.state.home + '/models.';
}

function drawDiscover() {
  const hub = store.state.hub;
  const published = store.state.models.filter((entry) => entry.published);
  const other = published.filter((entry) => !entry.runs);
  $('hub-text').textContent = hub.loading ? 'Looking up Manprot’s models on Hugging Face…'
    : hub.error ? hub.error + (hub.fetched ? ' This is the list from ' + ago(hub.fetched) + '.' : ' These are the models the harness already knows.')
      : hub.fetched ? 'Manprot’s public models on Hugging Face, newest first. List updated ' + ago(hub.fetched) + '.'
        : 'Manprot’s public models on Hugging Face, newest first.';
  $('hub-refresh').disabled = hub.loading;
  $('hub-list').replaceChildren(...published.filter((entry) => entry.runs).map((entry) => modelRow(entry, true)));
  $('hub-other-title').hidden = !other.length;
  $('hub-other').replaceChildren(...other.map((entry) => {
    const row = make('div', 'row');
    const about = describe(entry.label, entry.why);
    about.firstElementChild.append(pageLink(entry));
    row.append(about);
    return row;
  }));
}

function drawRuntime() {
  const model = store.state.model;
  for (const button of $('device-row').children) {
    button.classList.toggle('on', button.dataset.device === store.state.device);
    button.disabled = modelLocked();
  }
  const measured = model.ready ? model.measured : null;
  const devices = [];             // what the benchmark measured: name, detail, tokens per second, in use, all results
  if (measured && measured.gpu) {
    const formats = Object.entries(measured.formats || {});
    devices.push([model.gpu_name || 'GPU', FORMATS[measured.format] || '', measured.gpu, model.gpu,
      formats.map(([name, speed]) => (FORMATS[name] || name) + ': ' + rate(speed)).join('\n')]);
  }
  if (measured && measured.cpu) {
    devices.push(['CPU', measured.threads + (measured.threads === 1 ? ' thread' : ' threads'), measured.cpu, !model.gpu, '']);
  }
  $('device-list').replaceChildren(...devices.map(([name, detail, speed, used, all]) => {
    const row = make('div', 'row');
    row.append(describe(name, detail), make('span', 'value', rate(speed)), make('span', 'tag' + (used ? '' : ' unseen'), 'In use'));
    if (all) row.title = all;
    return row;
  }));
  $('device-text').textContent = model.activity ? nice(store.state.busy || model.activity)
    : !model.ready ? (model.installed ? 'Model not loaded. Choose a device to retry.' : 'Download a model first.')
    : !measured ? 'Running on ' + (model.gpu ? model.device : 'the CPU') + '.'
      : !model.gpu_name ? 'PyTorch sees no GPU on this computer.' : '';
  $('benchmark').disabled = modelLocked() || !model.ready;
  const engine = store.state.runtime;
  const row = make('div', 'row');
  row.append(describe(engine.name + ' ' + engine.version,
    [engine.backend ? 'Built for ' + engine.backend : '', 'Python ' + engine.python].filter(Boolean).join(' · '),
    'Runs Menro checkpoints (model.safetensors) on the GPU or the CPU.'), make('span', 'tag', 'In use'));
  $('engine-list').replaceChildren(row);
}

const CHECKS = ['Run as administrator', 'Reach your files', 'Change the system', 'Use the network',
  'See or stop other programs', 'Run without end'];
function drawSandbox() {
  const sandbox = store.state.sandbox;
  const check = sandbox.check;
  if (!sandbox.shell) {
    document.querySelector('#tab-sandbox .lead').textContent =
      'Shell commands and syntax checks are disabled. They require Linux with bubblewrap, prlimit and a user systemd session. Chat and file tools are available.';
    $('sandbox-list').hidden = $('sandbox-check').hidden = true;
  }
  const results = check.results.length ? check.results : CHECKS.map((title) => ({ title, detail: '', ok: null }));
  $('sandbox-list').replaceChildren(...results.map((result) => {
    const row = make('div', 'row');
    row.append(describe(result.title, result.detail), result.ok === null
      ? make('span', 'tag idle', check.running ? 'Checking' : 'Not checked')
      : make('span', 'tag' + (result.ok ? '' : ' bad'), result.ok ? 'Stopped' : 'Not stopped'));
    return row;
  }));
  $('sandbox-check').disabled = check.running;
  $('sandbox-when').textContent = check.running ? 'Checking. This takes about five seconds.'
    : check.when ? 'Checked at ' + check.when.slice(11, 16) + '.' : '';
  const limits = sandbox.limits;
  $('sandbox-limits').replaceChildren(...[
    ['Time for one command', limits.seconds + ' seconds'], ['Memory', limits.memory], ['Processes at once', String(limits.processes)],
    ['Size of one file', limits.file], ['Size of the folder', limits.folder + ', ' + limits.entries.toLocaleString('en-US') + ' files'],
  ].slice(sandbox.shell ? 0 : 3).map(([name, value]) => {
    const row = make('div', 'row slim');
    row.append(make('div', 'about', name), make('span', 'value', value));
    return row;
  }));
  $('sandbox-folder').textContent = sandbox.folder ? 'This chat’s files stay in ' + sandbox.folder + ' until you delete the chat.' : '';
}

function drawGeneral() {
  $('set-budget').disabled = chatLocked();
  if (document.activeElement !== $('set-budget')) $('set-budget').value = store.state.settings.budget || '';
  const theme = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
  for (const button of $('theme-row').children) button.classList.toggle('on', button.dataset.theme === theme);
  $('library-text').textContent = 'Soul.md says who the model is and Manprot.md where to find things. Add Markdown files with facts to knowledge-base and instructions to skills. Changes count from the next message. The folder is ' + store.state.home + '/model.';
  $('library-open').hidden = !desktop;
  $('home-text').textContent = 'Chats, downloads and settings are kept in ' + store.state.home + '.';
}

function drawSettings() {
  if (!store.state || !settings.open) return;
  const shown = JSON.stringify([tab, armed, store.state.models, store.state.download, store.state.hub, store.state.model, store.state.device,
    modelLocked(), store.state.model.activity && store.state.busy, store.state.runtime, store.state.sandbox, store.state.home, store.state.settings.budget, document.documentElement.dataset.theme]);
  if (shown === drawnAs) return;
  drawnAs = shown;
  TABS[tab]();
}
function showTab(name) {
  tab = name;
  for (const button of $('tabs').querySelectorAll('button')) {
    button.setAttribute('aria-selected', String(button.dataset.tab === name));
    button.tabIndex = button.dataset.tab === name ? 0 : -1;
  }
  for (const key of Object.keys(TABS)) $('tab-' + key).hidden = key !== name;
  drawSettings();
  // The published list is fetched when Discover is opened and the saved one is over six hours old.
  if (name === 'discover' && settings.open && !looked && !store.state.hub.loading &&
      (!store.state.hub.fetched || Date.now() / 1000 - store.state.hub.fetched > 6 * 3600)) {
    looked = true;
    modelAction('refresh');
  }
}
export function openSettings(name) {
  if (!store.state) return;
  closeMenu();
  closeSide();
  looked = false;
  drawnAs = '';
  if (!settings.open) settings.showModal();
  showTab(name || tab);
}
on('settings', openSettings);
$('settings-button').addEventListener('click', () => openSettings());
$('settings-close').addEventListener('click', () => settings.close());
$('tabs').addEventListener('click', (event) => {
  const button = event.target.closest('button');
  if (button) showTab(button.dataset.tab);
});
$('tabs').addEventListener('keydown', (event) => {
  if (!['ArrowDown', 'ArrowUp', 'ArrowRight', 'ArrowLeft'].includes(event.key)) return;
  event.preventDefault();
  const names = Object.keys(TABS);
  const forward = event.key === 'ArrowDown' || event.key === 'ArrowRight';
  const next = names[(names.indexOf(tab) + (forward ? 1 : names.length - 1)) % names.length];
  showTab(next);
  $('tabs').querySelector('[data-tab="' + next + '"]').focus();
});
$('hub-refresh').addEventListener('click', () => { looked = true; modelAction('refresh'); });
$('sandbox-check').addEventListener('click', () => post('/api/sandbox', { action: 'check' }).catch(quiet));
$('device-row').addEventListener('click', (event) => {
  const device = event.target.dataset.device;
  if (device) modelAction('device', { device });
});
$('benchmark').addEventListener('click', () => modelAction('benchmark'));
$('theme-row').addEventListener('click', (event) => {
  const theme = event.target.dataset.theme;
  if (!theme) return;
  document.documentElement.dataset.theme = theme;
  if (desktop) post('/api/theme', { theme }).catch(quiet);
  try { localStorage.setItem('manprot-theme', theme); } catch (error) { /* not saved */ }
  drawSettings();
});
$('library-open').addEventListener('click', () => post('/api/library').catch(quiet));
$('quit').addEventListener('click', () => {
  settings.close();
  post('/api/quit').then(() => toast('The harness has stopped.')).catch(quiet);
});
$('set-budget').addEventListener('change', (event) => {
  const value = event.target.value.trim();
  setting({ budget: value ? parseInt(value, 10) : null }).catch(quiet);
});
on('state', drawSettings);

/* ---- training data ---- */
let preparing = false;
$('dataset-create').addEventListener('click', async () => {
  if (preparing) return;
  const result = $('dataset-result');
  const save = $('dataset-save');
  preparing = true;
  $('dataset-create').disabled = true;
  save.hidden = true;
  $('dataset-create').classList.add('primary');
  result.hidden = false;
  result.textContent = 'Tokenizing and checking the training masks…';
  try {
    const info = await post('/api/dataset', { action: 'prepare' });
    result.textContent = [
      [plural(info.families, 'chat'), info.families < info.chats && plural(info.chats, 'version'),
        plural(info.tokens, 'token'), plural(info.redactions, 'redaction')].filter(Boolean).join(' · '),
      plural(info.likes, 'like') + ' · ' + plural(info.dislikes, 'dislike') + ' · ' +
        plural(info.skipped, 'empty or unreadable chat') + ' skipped',
      !info.train ? 'No trainable answers. This ZIP contains feedback only.'
        : !info.val ? 'One trainable conversation group. Add independent validation data before training.'
          : plural(info.train, 'training row') + ' · ' + plural(info.val, 'validation row'),
    ].join('\n');
    save.href = '/api/dataset?name=' + encodeURIComponent(info.name);
    save.download = info.name;
    save.textContent = 'Save ZIP · ' + (info.bytes < 1e6 ? Math.ceil(info.bytes / 1000) + ' kB' : megabytes(info.bytes));
    save.hidden = false;
    $('dataset-create').classList.remove('primary');
    save.focus();
  } catch (error) {
    result.textContent = 'No ZIP prepared. ' + error.message;
  } finally {
    $('dataset-create').disabled = false;
    preparing = false;
  }
});
if (desktop) {
  $('dataset-save').addEventListener('click', (event) => {
    event.preventDefault();
    saveFile({ archive: $('dataset-save').download });
  });
}
