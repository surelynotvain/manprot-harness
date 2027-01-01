/* Questions, editing a prompt, and confirming a deletion. */
import { on, store } from './store.js';
import { $ } from './dom.js';
import { post, quiet } from './api.js';
import { changeReply } from './transcript.js';

/* ---- a question with a one-line answer ---- */
let answerWith = null;
export function ask(text, value, secret) {
  if (answerWith) answerWith(null);
  $('ask-text').textContent = text;
  $('ask-input').type = secret ? 'password' : 'text';
  $('ask-input').value = value || '';
  if (!$('ask-dialog').open) $('ask-dialog').showModal();
  $('ask-input').focus();
  $('ask-input').select();
  return new Promise((resolve) => { answerWith = resolve; });
}
function answered(value) {
  const resolve = answerWith;
  answerWith = null;
  if ($('ask-dialog').open) $('ask-dialog').close();
  if (resolve) resolve(value);
}
$('ask-form').addEventListener('submit', (event) => { event.preventDefault(); answered($('ask-input').value); });
$('ask-cancel').addEventListener('click', () => answered(null));
$('ask-dialog').addEventListener('close', () => { if (answerWith) answered(null); });

let asked = '';                   // id of the harness's question on screen
on('state', () => {
  const question = store.state.question;
  if (question && question.id !== asked) {
    asked = question.id;
    ask(question.prompt, '', question.secret).then((answer) => {
      post('/api/answer', { id: question.id, text: answer || '', cancel: answer === null }).catch(quiet);
    });
  } else if (!question && asked) {
    asked = '';
    if ($('ask-dialog').open) $('ask-dialog').close('gone');
  }
});

/* ---- edit a prompt ---- */
let editing = null;
on('edit', (block) => {
  editing = block;
  $('edit-text').value = block.prompt;
  $('edit-submit').disabled = false;
  $('edit-dialog').showModal();
  $('edit-text').focus();
});
on('workspace', () => { if ($('edit-dialog').open) $('edit-dialog').close(); });
$('edit-cancel').addEventListener('click', () => $('edit-dialog').close());
$('edit-dialog').addEventListener('close', () => { editing = null; $('edit-text').value = ''; });
$('edit-text').addEventListener('input', () => { $('edit-submit').disabled = !$('edit-text').value.trim(); });
$('edit-text').addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter' && !event.isComposing) {
    event.preventDefault();
    $('edit-form').requestSubmit();
  }
});
$('edit-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!editing || $('edit-submit').disabled) return;
  $('edit-submit').disabled = true;
  try {
    await changeReply(editing, 'edit', { text: $('edit-text').value });
    $('edit-dialog').close();
  } catch (error) { $('edit-submit').disabled = false; }
});

/* ---- delete a chat ---- */
export function confirmRemoval(title, details, run) {
  const dialog = $('delete-dialog');
  $('delete-title').textContent = title;
  $('delete-details').textContent = details;
  dialog.returnValue = 'cancel';
  dialog.addEventListener('close', () => { if (dialog.returnValue === 'delete') run(); }, { once: true });
  dialog.showModal();
}
export function confirmDelete(row) {
  const all = row.count > 1 ? 'all ' + row.count + ' versions and their files' : row.story ? 'this adventure' : 'this chat and its files';
  confirmRemoval(row.count > 1 ? 'Delete all ' + row.count + ' versions?' : row.story ? 'Delete adventure?' : 'Delete chat?',
    'This permanently deletes ' + all + (row.story ? ': “' : ' for “') + row.title + '”.',
    () => post('/api/session', { action: 'delete', id: row.id, count: row.count }).catch(quiet));
}

for (const dialog of document.querySelectorAll('dialog')) {      // a press outside the dialog closes it
  dialog.addEventListener('mousedown', (event) => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    const inside = event.clientX >= box.left && event.clientX <= box.right && event.clientY >= box.top && event.clientY <= box.bottom;
    if (!inside) dialog.close();
  });
}
