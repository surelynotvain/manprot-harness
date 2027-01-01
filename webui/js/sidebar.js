/* The list of saved chats, its search, and the title of the open chat. */
import { store, canChange, chatLocked, fire, nice, on } from './store.js';
import { $, button, icon, make } from './dom.js';
import { get, post, quiet } from './api.js';
import { ask, confirmDelete } from './dialogs.js';
import { firstPrompt, showEmpty } from './transcript.js';

const app = $('app');
const list = $('sessions');
const search = $('search');
const narrow = matchMedia('(max-width: 900px)');

/* ---- showing and hiding ---- */
// On a wide window the sidebar stays hidden until it is asked for again. On a narrow one it lies over the chat.
export function closeSide() { app.classList.remove('side-open'); }
export function toggleSide() {
  if (narrow.matches) app.classList.toggle('side-open');
  else {
    const hidden = app.classList.toggle('side-hidden');
    try { localStorage.setItem('manprot-sidebar', hidden ? 'hidden' : ''); } catch (error) { /* not saved */ }
  }
  fire('frame');
}
try { app.classList.toggle('side-hidden', localStorage.getItem('manprot-sidebar') === 'hidden'); } catch (error) { /* shown */ }
$('menu-button').addEventListener('click', toggleSide);
$('side-hide').addEventListener('click', toggleSide);
$('scrim').addEventListener('click', toggleSide);
narrow.addEventListener('change', () => { closeSide(); fire('frame'); });

/* ---- the title ---- */
const isStory = () => store.state?.settings.mode === 'dungeon';
export function showTitle() {     // until the chat is saved under a name, its first message stands in
  const session = store.state?.session;
  const family = store.rows.find((row) => row.family === session?.family);
  const title = (family?.count > 1 ? family.title : session?.title) || firstPrompt();
  const secret = isStory() && !!store.state.prefs.blur;
  document.title = (secret ? 'Dungeon · ' : title ? title + ' · ' : '') + 'Manprot Harness';
  $('title').textContent = title || (isStory() ? 'New adventure' : 'New chat');
  $('title').classList.toggle('secret', secret && !!title);
}
on('title', showTitle);

/* ---- the list ---- */
function markCurrent() {
  for (const row of list.children) {
    row.classList.toggle('current', !!store.state && row.dataset.family === store.state.session.family);
  }
}
function act(name, title, symbol, run) {
  const node = button('act ' + name, null, run);
  node.title = title;
  node.append(icon(symbol));
  return node;
}
function sessionRow(row) {
  const node = make('div', 'session');
  node.dataset.id = row.id;
  node.dataset.family = row.family;
  const open = button('open', row.title, () => {
    post('/api/session', { action: 'open', id: row.id }).then((data) => fire('unsent', data.queued)).catch(quiet);
    closeSide();
    fire('frame');
  });
  const secret = row.story && !!store.state?.prefs.blur;     // the tooltip would give the name away
  open.title = (secret ? '' : row.title + '\n') + row.updated.slice(0, 19).replace('T', ' ') + ' · ' + nice(row.model);
  node.append(open,
    act('rename', 'Rename', 'edit', async () => {
      const title = await ask(row.story ? 'Name this adventure' : 'Name this chat', row.title, false);
      if (title && title.trim()) post('/api/session', { action: 'rename', id: row.id, title }).catch(quiet);
    }),
    act('delete', row.count > 1 ? 'Delete all ' + row.count + ' versions and their files' : row.story ? 'Delete this adventure' : 'Delete this chat and its files',
      'trash', () => confirmDelete(row)));
  return node;
}
const plain = (text) => text.normalize('NFD').replace(/\p{M}/gu, '').replace(/ł/g, 'l').replace(/Ł/g, 'L').toLowerCase();
const mine = () => store.rows.filter((row) => !!row.story === dungeon);
function found() {
  const words = plain(search.value).split(/\s+/).filter(Boolean);
  return words.length ? mine().filter((row) => words.every((word) => plain(row.title).includes(word))) : mine();
}
function draw() {
  const rows = found();
  if (!rows.length) {
    list.replaceChildren(make('div', 'empty-note', 
      mine().length ? (dungeon ? 'No adventure has this name.' : 'No chat title matches.')
        : dungeon ? 'Your adventures will be listed here.' : 'Your chats will be listed here.'));
    return;
  }
  const children = [];
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  let previous = '';
  for (const row of rows) {
    const days = Math.round((today - new Date(row.updated.slice(0, 10) + 'T00:00:00')) / 86400000);
    const group = days <= 0 ? 'Today' : days === 1 ? 'Yesterday' : days < 7 ? 'Previous 7 days' : 'Older';
    if (group !== previous) children.push(make('div', 'session-date', group));
    previous = group;
    children.push(sessionRow(row));
  }
  const offset = list.scrollTop;
  list.replaceChildren(...children);
  list.scrollTop = offset;
  markCurrent();
}
let request = 0;
export function loadSessions() {
  const mine = ++request;
  get('/api/sessions').then((data) => {
    if (mine !== request) return;
    const current = store.state?.session.family;
    const isNew = current && !store.rows.some((row) => row.family === current);
    store.rows = data.sessions;
    draw();
    showTitle();
    if (isNew && store.rows[0]?.family === current) list.scrollTop = 0;
    fire('rows');
  }).catch(quiet);
}
/* ---- chats or adventures ---- */
// Dungeon has a list of its own. Opening the one or the other kind also shows its list.
let dungeon = false;
function showList(stories) {
  if (dungeon === stories) return;
  dungeon = stories;
  search.value = '';
  list.scrollTop = 0;
  drawNav();
  draw();
}
function drawNav() {
  const nav = $('dungeon-button');
  app.classList.toggle('dungeon-list', dungeon);
  nav.hidden = !store.state?.dev && !dungeon;
  nav.setAttribute('aria-pressed', String(dungeon));
  nav.title = dungeon ? 'Back to your chats' : 'Text adventures, with a list of their own';
  $('new-chat').lastElementChild.textContent = dungeon ? 'New adventure' : 'New chat';
  $('new-chat').title = (dungeon ? 'New adventure' : 'New chat') + ' (Ctrl+Shift+O)';
  $('new-chat-top').title = $('new-chat').title;
  search.placeholder = dungeon ? 'Search adventures' : 'Search chats';
  list.setAttribute('aria-label', dungeon ? 'Saved adventures' : 'Saved chats');
}
$('dungeon-button').addEventListener('click', () => {
  showList(!dungeon);
  if (isStory() !== dungeon && !chatLocked()) newChat();    // while a reply is written only the list changes
});
on('state', () => {
  showTitle();
  const { before, state } = store;
  if (before?.session.id !== state.session.id) { showList(isStory()); markCurrent(); }
  if (before?.prefs.blur !== state.prefs.blur && before) draw();
  drawNav();
});

/* ---- search ---- */
search.addEventListener('input', () => { list.scrollTop = 0; draw(); });
search.addEventListener('keydown', (event) => {
  if (event.key === 'Enter') list.querySelector('.open')?.click();
  else if (event.key === 'ArrowDown') { event.preventDefault(); list.querySelector('.open')?.focus(); }
  else if (event.key !== 'Escape') return;
  if (event.key === 'ArrowDown') return;
  event.stopPropagation();
  search.value = '';
  draw();
  $('input').focus();
});
export function openSearch() {
  if (narrow.matches ? !app.classList.contains('side-open') : app.classList.contains('side-hidden')) toggleSide();
  search.focus();
  search.select();
}

/* ---- a new chat ---- */
export function newChat() {
  const asked = post('/api/session', { action: 'new', story: dungeon }).then((data) => fire('unsent', data.queued));
  if (canChange()) {
    showEmpty(true);
    list.querySelector('.current')?.classList.remove('current');
    asked.catch(() => { showEmpty(); markCurrent(); });
  } else asked.catch(quiet);
  closeSide();
  fire('frame');
  $('input').focus();
}
$('new-chat').addEventListener('click', newChat);
$('new-chat-top').addEventListener('click', newChat);
