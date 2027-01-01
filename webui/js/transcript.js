/* The conversation on screen: prompts, replies, thinking, and the steps the model took with its tools. */
import { store, desktop, on, fire, canChange, answering } from './store.js';
import { $, button, icon, make, plural } from './dom.js';
import { copyText, post, quiet } from './api.js';
import { md } from './markdown.js';
import { changesFiles, madeFile, parseCall, parseResult } from './steps.js';

export const blocks = new Map();       // id -> {id, kind, text, live, node}
const main = $('main');
const chat = $('chat');
const dirty = new Set();
let stick = true;
let lastTool = null;                   // the tool step waiting for its result
let lastPrompt = null, lastReply = null;
let group = null;                      // the open run of steps: {node, list, label, tools}
let drawn = false;                     // the first transcript has been laid out

/* ---- scrolling ---- */
export function scrollDown(force) {
  if (force) stick = true;
  if (stick) chat.scrollTop = chat.scrollHeight;
  $('jump').hidden = stick || chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80;
}
chat.addEventListener('scroll', () => {
  stick = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 60;
  $('jump').hidden = stick;
});
$('jump').addEventListener('click', () => scrollDown(true));

/* ---- the row of actions under a message ---- */
let versionAnchor = null;              // keep the reply in place while another version of it loads
function switchVersion(block, id) {
  if (!id || versionAnchor) return;
  versionAnchor = { id, index: block.index, y: block.node.getBoundingClientRect().top };
  post('/api/session', { action: 'version', id, from: block.session }).catch(() => { versionAnchor = null; });
}
export function changeReply(block, action, fields = {}) {
  return post('/api/reply', { session: block.session, index: block.index, action, ...fields });
}
function control(parent, name, label, symbol, run, hint = label) {
  const node = button('icon ' + name, null, run);
  node.title = hint;
  node.setAttribute('aria-label', label);
  node.disabled = name !== 'copy' && !canChange();
  node.append(icon(symbol));
  parent.append(node);
  return node;
}
function messageActions(message) {
  const prompt = message?.kind === 'user';
  const node = make('div', 'message-actions ' + (prompt ? 'prompt-actions' : 'reply-actions'));
  if (message) node.dataset.blockId = message.id;
  node.setAttribute('role', 'group');
  node.setAttribute('aria-label', prompt ? 'Prompt actions' : 'Reply actions');
  if (message) {
    control(node, 'copy', prompt ? 'Copy prompt' : 'Copy response', 'copy',
      (event) => copyText(event.currentTarget, message.text));
  }
  return node;
}
function replyActions(block) {
  const node = messageActions(block.answer);
  for (const [vote, label] of [[1, 'Like'], [-1, 'Dislike']]) {
    const rate = control(node, label.toLowerCase(), label, 'thumb', () => {
      changeReply(block, 'rate', { vote: block.vote === vote ? 0 : vote }).catch(quiet);
    });
    rate.setAttribute('aria-pressed', String(block.vote === vote));
  }
  control(node, 'retry', 'Regenerate', 'retry', () => { changeReply(block, 'regenerate').catch(quiet); },
    'Regenerate in a new version with a copy of the current files');
  const versions = store.rows.find((row) => row.active === block.session)?.versions?.[block.index];
  if (versions) {
    node.classList.add('pinned');
    const nav = make('div', 'versions');
    const arrow = (name, label) => {
      const id = versions[name];
      const step = control(nav, name, label, 'chevron', () => switchVersion(block, id));
      if (!id) { step.disabled = true; step.dataset.boundary = ''; }
    };
    arrow('previous', 'Previous version');
    const count = make('span', 'version-count', versions.number + ' / ' + versions.total);
    count.setAttribute('aria-live', 'polite');
    nav.append(count);
    arrow('next', 'Next version');
    node.append(nav);
  }
  if (block.vote) node.classList.add('pinned');
  return node;
}
function bindTurn(block) {
  // Only a saved turn has an editable transcript index. Tool calls can intervene.
  if (lastPrompt) control(lastPrompt.controls, 'edit', 'Edit prompt', 'edit', () => fire('edit', block));
  block.answer = lastReply;
  if (lastReply) lastReply.actions = block;
  lastReply?.controls.remove();
  lastPrompt = lastReply = null;
}
export function syncActions() {
  for (const node of document.querySelectorAll('.message-actions button:not(.copy)')) {
    node.disabled = !canChange() || node.hasAttribute('data-boundary');
  }
}

/* ---- steps: tool calls and thinking between a prompt and its answer ---- */
function stepRow(kind, symbol) {
  const node = make('details', 'block ' + kind);
  const summary = make('summary');
  const label = make('span', 'step-label');
  const target = make('span', 'step-target');
  const note = make('span', 'step-note');
  summary.append(icon(symbol), label, target, note);
  node.append(summary, make('div', 'body'));
  return { node, label, target, note, body: node.lastChild };
}
function openGroup() {
  if (group) return group;
  const node = make('details', 'steps few');
  node.open = true;
  const summary = make('summary');
  const label = make('span');
  summary.append(label, icon('chevron'));
  node.append(summary);
  $('blocks').append(node);
  group = { node, label, tools: 0 };
  return group;
}
function countStep(target) {
  target.tools++;
  target.label.textContent = target.tools + ' steps';
  target.node.classList.toggle('few', target.tools < 3);
}
function closeGroup(finished) {          // a long run folds away once the answer is saved
  if (finished) for (const node of $('blocks').querySelectorAll('.steps:not(.done)')) {
    node.classList.add('done');
    if (!node.classList.contains('few') && !node.contains(document.activeElement)) node.open = false;
  }
  group = null;
}
function drawTool(block) {
  const call = block.call;
  const row = block.row;
  const result = block.result == null ? null : parseResult(block.result, call);
  block.node.classList.toggle('live', !result && answering());
  block.node.classList.toggle('failed', !!result?.failed);
  row.label.textContent = result ? call.done : call.doing;
  row.target.textContent = call.target;
  row.target.title = call.target;
  row.note.textContent = result ? result.note : '';
  const file = result && !result.failed ? madeFile(call) : '';
  if (file && !row.open) {
    row.open = button('step-open', 'Open', (event) => { event.preventDefault(); fire('open-file', file); });
    row.note.after(row.open);
  }
  const parts = [];
  if (call.input) parts.push(make('pre', 'step-input', call.input));
  // "Wrote 12 bytes to x" repeats the row. Errors and real output are shown.
  if (result && (result.failed || !['write_file', 'edit_file'].includes(call.name))) {
    parts.push(make('pre', 'result', result.text));
  }
  row.body.replaceChildren(...parts);
}
function addTool(block) {
  block.call = parseCall(block.text);
  block.row = stepRow('tool', block.call.icon);
  block.node = block.row.node;
  const target = openGroup();
  target.node.append(block.node);
  countStep(target);
  drawTool(block);
  lastTool = block;
}
function addResult(block) {
  const tool = lastTool;
  lastTool = null;
  if (!tool) {
    block.kind = 'info';
    block.node = make('div', 'block info', block.text);
    $('blocks').append(block.node);
    return;
  }
  tool.result = block.text;
  drawTool(tool);
  if (changesFiles(tool.call)) fire('files-changed');
}
function drawThinking(block) {
  block.node.classList.toggle('live', !!block.live);
  block.row.label.textContent = block.live ? 'Thinking' : 'Thought';
  block.row.body.textContent = block.text.trim();
}
function addThinking(block) {
  block.row = stepRow('thinking', 'think');
  block.node = block.row.node;
  block.node.open = !!block.live;
  openGroup().node.append(block.node);
  drawThinking(block);
}

/* ---- blocks ---- */
function drawText(block) {
  if (block.kind === 'reply') {
    block.node.className = 'block reply md' + (block.live ? ' live' : '');
    block.node.innerHTML = md(block.text);
  } else {
    block.node.className = 'block ' + block.kind;
    block.node.textContent = block.text;
  }
}
function drawDraft(block) {         // a file or a command while it is being written: always at its newest line
  const pre = block.row.body.firstChild;
  const follow = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
  pre.textContent = block.text;
  if (follow) pre.scrollTop = pre.scrollHeight;
  block.row.note.textContent = plural(block.text.split('\n').length, 'line');
}
function addDraft(block) {
  const command = block.tool === 'run_shell';
  block.row = stepRow('tool draft live', command ? 'terminal' : 'edit');
  block.node = block.row.node;
  block.node.open = true;
  block.row.label.textContent = command ? 'Writing a command' : block.tool === 'edit_file' ? 'Editing' : 'Writing';
  block.row.target.textContent = block.target;
  block.row.body.append(make('pre', 'step-input'));
  openGroup().node.append(block.node);
  drawDraft(block);
}
function addPart(block) {           // a part of an adventure
  block.node = make('div');
  fire('part', block);
  $('blocks').append(block.node);
}
function addText(block) {
  block.node = make('div');
  if (block.kind !== 'status') closeGroup(false);
  drawText(block);
  $('blocks').append(block.node);
  if (block.kind === 'user') {
    lastPrompt = block;
    lastReply = null;
  } else if (block.kind === 'reply') lastReply = block;
  else return;
  block.controls = messageActions(block);
  block.node.after(block.controls);
}
function add(block, fresh) {
  blocks.set(block.id, block);
  if (block.kind === 'observation') addResult(block);
  else if (block.kind === 'tool') addTool(block);
  else if (block.kind === 'thinking') addThinking(block);
  else if (block.kind === 'draft') addDraft(block);
  else if (block.kind === 'part') addPart(block);
  else if (block.kind === 'actions') {
    bindTurn(block);
    closeGroup(true);
    block.node = replyActions(block);
    $('blocks').append(block.node);
  } else addText(block);
  if (block.node) {
    if (!block.answer) block.node.dataset.blockId = block.id;
    if (fresh) block.node.classList.add('fresh');
  }
  if (block.kind === 'user' && fresh) fire('title');
}
function redraw(block) {
  if (!block?.node) return;
  if (block.kind === 'actions') {
    const node = replyActions(block);
    block.node.replaceWith(node);
    block.node = node;
  } else if (block.kind === 'thinking') drawThinking(block);
  else if (block.kind === 'tool') drawTool(block);
  else if (block.kind === 'draft') drawDraft(block);
  else if (block.kind === 'part') fire('part', block);
  else drawText(block);
}
function drop(block) {
  if (!block) return;
  const steps = block.node?.closest('.steps');
  block.node?.remove();
  block.controls?.remove();
  if (steps && !steps.querySelector('.block')) {
    steps.remove();
    if (group?.node === steps) group = null;
  }
  if (block === lastReply) lastReply = null;
  blocks.delete(block.id);
}
function clear() {
  fire('cleared');
  blocks.clear();
  dirty.clear();
  lastTool = lastPrompt = lastReply = group = null;
  $('blocks').replaceChildren();
  stick = true;
}

/* ---- painting, at most once a frame ---- */
// An empty chat has the message box in the middle. The box glides down once there is a transcript.
function setEmpty(empty) {
  const composer = $('composer');
  const from = composer.getBoundingClientRect().top;
  const changed = main.classList.contains('empty') !== empty;
  main.classList.toggle('empty', empty);
  main.classList.remove('loading');
  if (drawn && changed && composer.animate && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const moved = from - composer.getBoundingClientRect().top;
    if (moved) {
      composer.animate([{ transform: 'translateY(' + moved + 'px)' }, { transform: 'none' }],
        { duration: 260, easing: 'cubic-bezier(.2, .8, .2, 1)' });
    }
  }
  drawn = true;
}
let emptyTimer = 0;
function layout() {
  clearTimeout(emptyTimer);
  if (blocks.size || !drawn) setEmpty(blocks.size === 0);
  else emptyTimer = setTimeout(() => setEmpty(blocks.size === 0), 140);   // opening another chat clears, then fills
}
// A new chat is shown at once. The harness may still be busy loading the model; it takes requests in order, so whatever
// is typed next lands in the new chat. If it refuses, the old transcript is still there to show again.
export function showEmpty(empty = blocks.size === 0) {
  clearTimeout(emptyTimer);
  drawn = false;                // no glide: the box is simply there
  setEmpty(empty);
}
export function showWaiting() {  // a quiet dot before any text arrives, or what the model is working on out of sight
  const busy = [...blocks.values()].some((block) => block.live) || !!lastTool;
  const doing = store.state?.busy || '';
  $('blocks').classList.toggle('waiting', answering() && !busy);
  $('blocks').toggleAttribute('data-doing', doing.endsWith('…'));
  if (doing.endsWith('…')) $('blocks').dataset.doing = doing;
}
let framed = false;
export function later(id) {
  if (id != null) dirty.add(id);
  if (framed) return;
  framed = true;
  requestAnimationFrame(() => {
    framed = false;
    for (const key of dirty) redraw(blocks.get(key));
    dirty.clear();
    layout();
    showWaiting();
    scrollDown();
  });
}

/* ---- changes from the harness ---- */
export const operations = {
  snapshot(op) {
    clear();
    for (const block of op.blocks) add({ ...block, live: block.id === op.live }, false);
  },
  block(op) { add({ ...op, live: !!op.live }, true); },
  rating(op) {
    const block = blocks.get(op.id);
    if (block) { block.vote = op.vote; dirty.add(op.id); }
  },
  append(op) {
    const block = blocks.get(op.id);
    if (block) { block.text += op.text; dirty.add(op.id); }
  },
  close(op) {
    const block = blocks.get(op.id);
    if (!block) return;
    block.live = false;
    if (block.kind === 'thinking') block.node.open = false;
    dirty.add(op.id);
  },
  text(op) {                      // a part of a story was changed or tidied up
    const block = blocks.get(op.id);
    if (block) { block.text = op.text; dirty.add(op.id); }
  },
  kind(op) {                      // the model answered inside its thinking: that text is the reply
    const block = blocks.get(op.id);
    if (!block) return;
    drop(block);
    add({ id: block.id, kind: op.kind, text: block.text, live: false }, false);
  },
  remove(op) { drop(blocks.get(op.id)); },
  clear,
};

on('rows', () => {                // version arrows come with the list of chats
  for (const block of blocks.values()) {
    if (block.kind !== 'actions') continue;
    redraw(block);
    if (block.session === versionAnchor?.id && block.index === versionAnchor.index) {
      const anchor = versionAnchor;
      versionAnchor = null;
      requestAnimationFrame(() => {
        if (!block.node.isConnected) return;
        stick = false;
        chat.scrollTop += block.node.getBoundingClientRect().top - anchor.y;
      });
    }
  }
});

$('blocks').addEventListener('click', (event) => {
  const copy = event.target.closest('[data-copy]');
  if (copy) copyText(copy, copy.closest('.codeblock').querySelector('code').textContent);
});

export function firstPrompt() {
  for (const block of blocks.values()) {
    if (block.kind === 'user') return block.text.replace(/\s+/g, ' ').trim().slice(0, 80);
  }
  return '';
}
export const lastMessage = () => lastReply;
