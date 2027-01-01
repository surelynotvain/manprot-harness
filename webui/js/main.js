/* Starts the page: the live connection to the harness, and the keys that work everywhere. */
import { answering, chatLocked, desktop, fire, on, store } from './store.js';
import { $, toast } from './dom.js';
import { get, post, quiet } from './api.js';
import { closeMenu } from './menu.js';
import { later, operations, showWaiting, syncActions } from './transcript.js';
import './dialogs.js';
import { loadSessions, newChat, openSearch, toggleSide } from './sidebar.js';
import { countFiles } from './files.js';
import { escapeTurn } from './story.js';
import { startComposer, stop } from './composer.js';
import { openSettings } from './settings.js';
import './context.js';

/* ---- state ---- */
function setState(next) {
  store.before = store.state;
  store.state = next;
  if (next.preview !== store.before?.preview) fire('workspace');
  if (chatLocked() !== chatLocked(store.before)) syncActions();
  fire('state');
  showWaiting();
}
function setOnline(value) {
  if (store.online === value) return;
  store.online = value;
  syncActions();
  fire('online');
}

function handle(op) {
  if (op.op === 'stopped') { setOnline(false); return; }
  setOnline(true);
  if (op.op === 'state') setState(op.state);
  else if (op.op === 'sessions') { loadSessions(); countFiles(); }
  else if (op.op === 'notice') toast(op.text);
  else if (op.op === 'unsent') fire('unsent', op.queued, op.kind);
  else if (Object.hasOwn(operations, op.op)) {
    operations[op.op](op);
    if (op.op === 'snapshot') { setState(op.state); loadSessions(); }
    later();
  }
}

/* ---- keys ---- */
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') {
    if (closeMenu(true) || document.querySelector('dialog[open]')) return;
    if (store.state && (answering() || store.state.queued.length)) stop();
    else if (document.activeElement === $('input') || document.activeElement?.closest('#kinds')) escapeTurn();
    return;
  }
  if (!(event.ctrlKey || event.metaKey) || event.altKey || !store.state || document.querySelector('dialog[open]')) return;
  const key = event.key.toLowerCase();
  const run = key === 'k' && !event.shiftKey ? openSearch
    : key === 'b' && !event.shiftKey ? toggleSide
      : key === ',' ? () => openSettings()
        : (key === 'o' && event.shiftKey) || (key === 'n' && desktop && !event.shiftKey) ? newChat : null;
  if (!run) return;
  event.preventDefault();
  run();
});

/* ---- the desktop window ---- */
// The native title bar lies over the header and moves the window. It leaves these buttons to the page.
if (desktop) {
  let sent = '';
  const report = () => requestAnimationFrame(() => {
    const holes = [...document.querySelectorAll('[data-window-control]')].map((node) => node.getBoundingClientRect())
      .filter((box) => box.width).map((box) => [box.x, box.y, box.width, box.height].map(Math.round));
    const now = JSON.stringify(holes);
    if (now !== sent) { sent = now; post('/api/frame', { holes }).catch(quiet); }
  });
  on('frame', report);
  new ResizeObserver(report).observe($('top'));
  new ResizeObserver(report).observe($('files-button'));
  report();
}

/* ---- live connection ---- */
let retry = 0;
function connect() {              // every new connection starts with the whole transcript, so a restart just continues
  const events = new EventSource('/api/events');
  events.onmessage = (event) => handle(JSON.parse(event.data));
  events.onerror = () => {
    setOnline(false);
    if (events.readyState !== EventSource.CLOSED) return;      // the browser keeps trying on its own
    clearTimeout(retry);
    retry = setTimeout(connect, 2000);
  };
}
if (desktop) {
  window.manprotEvents = (events) => events.forEach(handle);
  get('/api/subscribe').catch(() => toast('Could not connect to the local model process.'));
} else connect();
startComposer();
