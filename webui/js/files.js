/* The files of the open chat. */
import { desktop, fire, on, store } from './store.js';
import { $, button, make, toast } from './dom.js';
import { fileQuery, get, post, quiet, saveFile } from './api.js';

let openFile = '';
let request = 0;
export const openPath = () => openFile;

export function countFiles() {
  const key = store.state?.preview;
  if (!key) return;
  get('/api/files?key=' + key).then((data) => {
    if (key !== store.state.preview) return;
    $('files-count').textContent = data.files.length ? String(data.files.length) : '';
    if (!$('files').hidden) draw(data.files);
    fire('frame');
  }).catch(quiet);
}
let counting = 0;
on('files-changed', () => {       // a run of tool steps asks for the list once
  clearTimeout(counting);
  counting = setTimeout(countFiles, 120);
});

const size = (bytes) => bytes < 1000 ? bytes + ' B' : (bytes / 1000).toFixed(1) + ' kB';
function draw(files) {
  if (files.length) {
    $('file-list').replaceChildren(...files.map((file) => {
      const node = button('', file.path, () => showFile(file.path));
      node.dataset.path = file.path;
      node.append(make('span', '', size(file.size)));
      return node;
    }));
  } else {
    $('file-list').replaceChildren(make('div', 'empty-note', 'No files yet. Ask the model to write one, or add a file.'));
  }
  if (openFile && !files.some((file) => file.path === openFile)) closeFile();
}
export function closeFile() {
  ++request;
  openFile = '';
  $('file-name').textContent = '';
  $('file-text').textContent = '';
  $('file-download').removeAttribute('href');
  $('file-view').hidden = true;
  $('file-list').hidden = false;
  $('file-frame').removeAttribute('src');
}
export function showFile(path, preview = false) {
  const mine = ++request;
  const query = fileQuery(path);
  get('/api/file' + query).then((data) => {
    if (mine !== request) return;
    openFile = path;
    $('file-name').textContent = path;
    $('file-text').textContent = data.content;
    $('file-text').hidden = false;
    $('file-frame').hidden = true;
    $('file-frame').removeAttribute('src');
    $('file-preview').hidden = !/\.html?$/i.test(path);
    $('file-preview').textContent = 'Preview';
    $('file-download').href = '/api/download' + query;
    $('file-list').hidden = true;
    $('file-view').hidden = false;
    if (preview && !$('file-preview').hidden) $('file-preview').click();
  }).catch((error) => toast(error.message));
}
$('file-back').addEventListener('click', closeFile);
$('file-preview').addEventListener('click', () => {
  const preview = $('file-frame').hidden;
  $('file-frame').hidden = !preview;
  $('file-text').hidden = preview;
  $('file-preview').textContent = preview ? 'Source' : 'Preview';
  if (preview) {
    $('file-frame').src = (desktop ? 'manprot://preview/' : '/preview/') + store.state.preview + '/' +
      openFile.split('/').map(encodeURIComponent).join('/');
  } else $('file-frame').removeAttribute('src');
});

export function toggleFiles(show) {
  $('files').hidden = !show;
  $('app').classList.toggle('with-files', show);
  $('files-button').setAttribute('aria-pressed', String(show));
  if (show) { fire('files-open'); closeFile(); countFiles(); }
}
on('files', toggleFiles);
$('files-button').addEventListener('click', () => toggleFiles($('files').hidden));
$('files-close').addEventListener('click', () => toggleFiles(false));
on('open-file', (path) => {       // from a step in the chat
  toggleFiles(true);
  showFile(path, /\.html?$/i.test(path));
});
on('workspace', () => {           // another chat: nothing of the last one stays on screen
  closeFile();
  $('file-list').replaceChildren();
  $('files-count').textContent = '';
  countFiles();
});

/* ---- adding a file ---- */
let uploadKey = '';
export function pickFile() {
  uploadKey = store.state.preview;
  $('upload').click();
}
$('files-add').addEventListener('click', pickFile);
export async function addFile(file, key = store.state.preview) {
  if (file.size > 256000) { toast('Add text files of up to 256 KB.'); return; }
  const content = await file.text();
  post('/api/upload', { name: file.name, content, key }).then((data) => {
    toast('Added ' + data.path + '. The model can read it.');
    countFiles();
  }).catch(quiet);
}
$('upload').addEventListener('change', (event) => {
  const file = event.target.files[0];
  event.target.value = '';
  if (file) addFile(file, uploadKey);
});
if (desktop) {
  $('file-download').addEventListener('click', (event) => {
    event.preventDefault();
    saveFile({ file: openFile, key: store.state.preview });
  });
}
